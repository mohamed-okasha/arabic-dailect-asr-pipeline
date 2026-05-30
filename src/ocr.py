"""Frame sampling + Gemma 4 E2B OCR to detect on-screen captions.

Gemma 4 E2B is a small multimodal model (image+text) served by a local
Unsloth Studio instance; we call its OpenAI-compatible HTTP API. We
sample frames at a fixed interval, crop the caption band, and ask the
model to transcribe the Arabic caption. Consecutive frames with the same
text are merged into caption windows.

The Unsloth Studio server must already be running (see config.py). The
model reasons inside a <think>...</think> block before answering; that
block is stripped, leaving only the caption text.

For debugging, ocr_frames() writes every OCR'd speech-frame result to
`ocr.jsonl` in the same folder as the frames. Empty text means the model
did not find a usable Arabic caption in that frame.
"""
import base64
import io
import json
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:  # optional unless ENABLE_OCR_PREPROCESSING is true
    cv2 = None
    np = None
from PIL import Image

from config import (
    FRAMES, KEEP_DEBUG_FRAMES, OCR_SAMPLE_INTERVAL, CAPTION_CROP,
    CAPTION_CROPS, MIN_CAPTION_CHARS,
    OCR_API_BASE, OCR_API_KEY, OCR_MODEL, OCR_MAX_TOKENS, OCR_TIMEOUT,
    MAX_LEADING_BLANK_FRAMES, MAX_TRAILING_BLANK_FRAMES,
    ENABLE_OCR_PREPROCESSING, OCR_PREPROCESSING_MODE,
    ENABLE_OCR_LLM_JUDGE, ENABLE_JUDGE_ENHANCED_CROP, OCR_JUDGE_MAX_FRAMES,
    DROP_LEADING_TITLE_FRAME,
    STOP_VIDEO_AFTER_BLANK_LEADING_SEGMENT,
)

# Instruction given to the model for each frame. Kept terse and explicit:
# return only the caption text, nothing else, and an empty string when the
# frame has no readable caption (so blank frames don't get hallucinated).
OCR_PROMPT = (
    "This is a frame from a short video. Transcribe ONLY the burned-in "
    "caption/subtitle text visible in the image, exactly as written. "
    "Ignore all other text in the scene, including "
    "logos, watermarks, usernames, labels, signs, posters, and text printed on clothes such as t-shirts. "
    "Output only the caption/subtitle text if text appears as an overlay with consistent screen position, strong styling (colored fonts, outlines, shadows, backgrounds, karaoke effects, or animated typography), "
    "Output just the text, nothing else. If there is no readable caption "
    "text, output nothing. Do not translate, explain, or describe the image. "
    "Preserve the exact visible Arabic letters, especially final letters such "
    "as ا, و, وا, ى, ي, ة, ه, and hamza/alef forms. Do not normalize dialect "
    "words to Modern Standard Arabic."
)

OCR_JUDGE_PROMPT = (
    "You are a strict Arabic subtitle OCR judge. The OCR rows are noisy hints, "
    "not truth. You will receive JSON rows, then each matching video frame in "
    "the same order with a label before the image. Return ONLY a JSON array "
    "with exactly the same number of rows and the same frame and ts values. "
    "For each row, inspect the frame and choose the best Arabic subtitle text "
    "visible in that frame. Correct OCR character mistakes when the visual "
    "evidence and neighboring rows make the intended word clear. Treat adjacent "
    "rows as a time sequence: if several adjacent rows are the same spoken word "
    "or phrase with small OCR variations, first infer the single canonical text "
    "from all those frames, then keep the canonical text in each duplicate row "
    "so timing can still cover the full spoken word. The pipeline will remove "
    "duplicate text later without shortening audio. Do "
    "not keep malformed variants caused by stray final letters, hamza/alef "
    "confusion, missing dots, or repeated glyphs when the surrounding frames "
    "make the intended word clear. For thick white text with black outline, "
    "compare the full frame, original caption crop, and enhanced caption crop "
    "before deciding. Be careful with Arabic letter identity: distinguish ذ "
    "from د, do not add ن unless it is visibly present, and do not normalize "
    "Libyan dialect spellings such as هاذو into MSA-like variants. If the same "
    "word appears twice inside one "
    "row because of OCR duplication, keep it once. If a row is a title/cover "
    "caption rather than the spoken subtitle, set it to text='' and "
    "has_caption=false. Do not preserve OCR typos just because they appear in "
    "the JSON. Pay special attention to the first one or two frames: many "
    "short videos start with a thumbnail/title card that summarizes the video "
    "before the actor starts speaking. If the first row is a longer title, "
    "hook, tutorial title, or thumbnail caption and the next rows begin the "
    "word-by-word spoken subtitles, set that title row to text='' and "
    "has_caption=false. Do not invent text that is not visible."
)

# Gemma 4 wraps its reasoning in <think>...</think> before the answer.
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)

# If OCR output contains any of these, the model is describing/refusing
# instead of transcribing -> treat as no caption.
_HALLUCINATION_MARKERS = (
    "no readable caption",
    "no caption",
    "there is no text",
    "the image shows",
    "this is a frame",
    "i cannot",
    "i'm sorry",
)


def _is_hallucination(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in _HALLUCINATION_MARKERS)


def _is_spaced_single_letters(text: str) -> bool:
    # Output like "ي ب ة ي ت ي" or "ا ل ا" is almost always Gemma
    # hallucinating on a non-caption crop. Real captions can include short
    # function words ("و", "في", "من", "إلى"), so we don't reject on a few
    # single-letter tokens - only when the majority of tokens are single
    # Arabic letters, which is the hallucination signature.
    tokens = text.split()
    if len(tokens) < 2:
        return False
    singles = sum(1 for t in tokens if len(t) == 1 and "؀" <= t <= "ۿ")
    return singles >= 2 and singles / len(tokens) >= 0.6


# The model may wrap the result, e.g. 'The text is: "..."' or stray tags.
# Strip these so transcripts contain only the caption text.
_WRAPPER_PREFIX = re.compile(
    r'^\s*(the\s+)?(caption|text)(\s+is)?\s*[:\-]?\s*', re.IGNORECASE
)
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")


def _clean(text: str) -> str:
    text = _HTML_TAG.sub("", text)
    text = _WRAPPER_PREFIX.sub("", text)
    text = text.strip().strip('"').strip("'").strip()
    return text


def _remove_repeated_words(text: str) -> str:
    words = text.split()
    out: list[str] = []
    for word in words:
        if not out or out[-1] != word:
            out.append(word)
    return " ".join(out)


def _normalize_for_compare(text: str) -> str:
    text = _remove_repeated_words(_clean(text))
    text = re.sub(r"[\u064b-\u065f\u0670]", "", text)
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", text).strip()


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(
                prev[j] + 1,
                cur[j - 1] + 1,
                prev[j - 1] + (ca != cb),
            ))
        prev = cur
    return prev[-1]


def _is_near_duplicate(a: str, b: str) -> bool:
    na = _normalize_for_compare(a)
    nb = _normalize_for_compare(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if na in nb or nb in na:
        return True
    return _levenshtein(na, nb) <= max(1, round(max(len(na), len(nb)) * 0.25))


def _token_set(text: str) -> set[str]:
    return {t for t in _normalize_for_compare(text).split() if t}


def _looks_like_leading_title(first: dict, second: dict) -> bool:
    """Detect title/thumbnail text before the first real subtitle."""
    first_text = _clean(first.get("text", ""))
    second_text = _clean(second.get("text", ""))
    if not DROP_LEADING_TITLE_FRAME or not first_text or not second_text:
        return False

    first_tokens = _token_set(first_text)
    second_tokens = _token_set(second_text)
    if len(first_tokens) < 3 or len(first_text) < len(second_text) * 1.5:
        return False
    if _normalize_for_compare(second_text) in _normalize_for_compare(first_text):
        return True
    if not second_tokens:
        return False
    return len(first_tokens & second_tokens) / len(second_tokens) >= 0.8


def _delete_frame_if_configured(frame: Path):
    if not KEEP_DEBUG_FRAMES:
        frame.unlink(missing_ok=True)


def _postprocess_ocr_rows(rows: list[dict]) -> list[dict]:
    """Apply generic cleanup after OCR/judge before writing ocr.jsonl."""
    normalized: list[dict] = []
    cleaned: list[dict] = []
    changed = 0
    dropped = 0
    for row in rows:
        text = _remove_repeated_words(_clean(row.get("text", "")))
        if not text or len(text) < MIN_CAPTION_CHARS or not has_arabic(text):
            original_text = _remove_repeated_words(_clean(row.get("original_text", "")))
            if (
                normalized
                and original_text
                and _is_near_duplicate(normalized[-1]["text"], original_text)
            ):
                normalized[-1]["end_ts"] = row["ts"]
                normalized[-1].setdefault("span_frames", [normalized[-1]["frame"]])
                normalized[-1]["span_frames"].append(row["frame"])
            dropped += 1
            continue

        new_row = {
            "frame": row["frame"],
            "ts": row["ts"],
            "end_ts": row.get("end_ts", row["ts"]),
            "text": text,
            "has_caption": True,
        }
        if new_row["text"] != row.get("text", ""):
            changed += 1
        normalized.append(new_row)

    if len(normalized) >= 2 and _looks_like_leading_title(normalized[0], normalized[1]):
        normalized = normalized[1:]
        dropped += 1

    for row in normalized:
        if cleaned and _is_near_duplicate(cleaned[-1]["text"], row["text"]):
            cleaned[-1]["end_ts"] = row.get("end_ts", row["ts"])
            cleaned[-1].setdefault("span_frames", [cleaned[-1]["frame"]])
            cleaned[-1]["span_frames"].extend(row.get("span_frames", [row["frame"]]))
            dropped += 1
            continue
        cleaned.append(row)


    print(f"  [cleanup] normalized {changed} row(s), dropped {dropped} duplicate/blank row(s)")
    return cleaned


def _extract_json_array(text: str) -> list | None:
    text = _THINK_BLOCK.sub("", text).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, list) else None


# Arabic Unicode ranges: main block, supplement, extended-A, presentation forms.
_ARABIC = re.compile(
    r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]"
)


def has_arabic(text: str) -> bool:
    """True if the text contains at least one Arabic letter."""
    return bool(_ARABIC.search(text))


class OcrServerError(RuntimeError):
    """Raised when the OCR server is unreachable or a request fails.

    Distinct from a normal 'no caption' result: callers must NOT treat
    this as 'frame has no Arabic text' (and so must not delete the frame).
    """


def check_server():
    """Verify Unsloth Studio is reachable. Call once before OCR-ing frames."""
    try:
        req = urllib.request.Request(
            f"{OCR_API_BASE}/models",
            headers={"Authorization": f"Bearer {OCR_API_KEY}"},
        )
        urllib.request.urlopen(req, timeout=15)
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        raise OcrServerError(
            f"OCR server not reachable at {OCR_API_BASE} ({e}). "
            "Start it with: unsloth studio -H 0.0.0.0 -p 8888"
        ) from e


def sample_frames(
    video: Path,
    max_frames: int | None = None,
) -> list[tuple[float, Path]]:
    """Extract frames every OCR_SAMPLE_INTERVAL seconds.

    Returns list of (timestamp, frame_path).
    """
    out_dir = FRAMES / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("f_*.jpg"):
        old.unlink(missing_ok=True)
    fps = 1.0 / OCR_SAMPLE_INTERVAL
    cmd = [
        "ffmpeg", "-y", "-i", str(video),
        "-vf", f"fps={fps}",
        str(out_dir / "f_%05d.jpg"),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    frames = sorted(out_dir.glob("f_*.jpg"))
    if max_frames is not None:
        print(f"  [debug] processing first {max_frames}/{len(frames)} "
              "sampled frames")
        frames = frames[:max_frames]
    # Frame N (1-indexed) corresponds to time (N-0.5)/fps roughly midpoint.
    return [((i + 0.5) * OCR_SAMPLE_INTERVAL, f) for i, f in enumerate(frames)]


def _crop_caption(img: Image.Image, crop: tuple[float, float] | None = None) -> Image.Image:
    w, h = img.size
    crop = crop or CAPTION_CROP
    top = int(h * crop[0])
    bottom = int(h * crop[1])
    return img.crop((0, top, w, bottom))


def _caption_crops(img: Image.Image) -> list[Image.Image]:
    return [_crop_caption(img, crop) for crop in CAPTION_CROPS]


def _img_data_url(img: Image.Image) -> str:
    """Encode a PIL image as a base64 JPEG data URL for the chat API."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _chat_completion_content(content: list[dict], max_tokens: int | None = None) -> str:
    payload = {
        "model": OCR_MODEL,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": max_tokens or OCR_MAX_TOKENS,
    }
    req = urllib.request.Request(
        f"{OCR_API_BASE}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {OCR_API_KEY}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=OCR_TIMEOUT) as r:
            body = json.loads(r.read())
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        raise OcrServerError(f"OCR request failed: {e}") from e
    return body["choices"][0]["message"]["content"]


def _preprocess_caption_crop(img: Image.Image) -> Image.Image:
    """Improve text contrast for OCR without modifying the saved frame."""
    if cv2 is None or np is None:
        raise RuntimeError(
            "ENABLE_OCR_PREPROCESSING=True requires opencv-python. "
            "Install dependencies with: pip install -r requirements.txt"
        )
    if OCR_PREPROCESSING_MODE == "light":
        return _preprocess_caption_crop_light(img)
    if OCR_PREPROCESSING_MODE == "aggressive":
        return _preprocess_caption_crop_aggressive(img)
    raise ValueError(
        "OCR_PREPROCESSING_MODE must be 'light' or 'aggressive', got "
        f"{OCR_PREPROCESSING_MODE!r}"
    )


def _preprocess_caption_crop_light(img: Image.Image) -> Image.Image:
    """Gentle enhancement: preserve Arabic glyphs and color edges."""
    arr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    arr = cv2.resize(arr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(arr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_chan = clahe.apply(l_chan)
    enhanced = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    sharp = cv2.addWeighted(
        enhanced, 1.25, cv2.GaussianBlur(enhanced, (0, 0), 0.8), -0.25, 0
    )
    return Image.fromarray(cv2.cvtColor(sharp, cv2.COLOR_BGR2RGB))


def _preprocess_caption_crop_aggressive(img: Image.Image) -> Image.Image:
    """High-contrast binary cleanup; useful for some plain captions only."""
    arr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    sharp = cv2.addWeighted(
        arr, 1.6, cv2.GaussianBlur(arr, (0, 0), 1.0), -0.6, 0
    )
    thresh = cv2.adaptiveThreshold(
        sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 9,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    return Image.fromarray(cleaned).convert("RGB")


def _prepare_ocr_image(img: Image.Image) -> Image.Image:
    if ENABLE_OCR_PREPROCESSING:
        return _preprocess_caption_crop(img)
    return img


def _prepare_judge_image(frame_path: Path) -> Image.Image:
    """Use the original frame for the judge so it can see visual context."""
    return Image.open(frame_path).convert("RGB")


def _prepare_judge_crop(frame_path: Path) -> Image.Image:
    """Use an unthresholded crop so the judge can zoom into subtitle text."""
    crops = _caption_crops(Image.open(frame_path).convert("RGB"))
    width = max(c.width for c in crops)
    height = sum(c.height for c in crops)
    combined = Image.new("RGB", (width, height), "white")
    y = 0
    for crop in crops:
        combined.paste(crop, (0, y))
        y += crop.height
    return combined


def _prepare_judge_enhanced_crop(frame_path: Path) -> Image.Image | None:
    """Light-enhanced judge crop; keeps main OCR unchanged."""
    if not ENABLE_JUDGE_ENHANCED_CROP or cv2 is None or np is None:
        return None
    return _preprocess_caption_crop_light(_prepare_judge_crop(frame_path))


def ocr_image(img: Image.Image) -> str:
    """Run Gemma 4 E2B on a PIL image via the Unsloth Studio API.

    Returns cleaned caption text, or '' if the model read no caption.
    Raises OcrServerError on a network/HTTP failure - callers must keep
    distinguishing 'server problem' from 'frame has no caption'.
    """
    raw = _chat_completion_content([
        {"type": "text", "text": OCR_PROMPT},
        {"type": "image_url", "image_url": {"url": _img_data_url(img)}},
    ])
    # Drop the model's <think>...</think> reasoning, keep the answer.
    out = _THINK_BLOCK.sub("", raw).strip()
    if _is_hallucination(out):
        return ""
    return _clean(out)


def ocr_frame(
    frame_path: Path, preferred_idx: int | None = None
) -> tuple[str, int | None]:
    """OCR the caption band of one frame.

    Returns (text, winning_crop_index). text is '' when no crop produced a
    usable Arabic caption; winning_crop_index is None in that case.

    If preferred_idx is given, that crop is tried first (a band that worked
    on previous frames of the same video is very likely to work again), and
    only on failure do we fall back to the full sweep.
    """
    img = Image.open(frame_path).convert("RGB")
    crops = _caption_crops(img)
    if preferred_idx is not None and 0 <= preferred_idx < len(crops):
        order = [preferred_idx] + [i for i in range(len(crops)) if i != preferred_idx]
    else:
        order = list(range(len(crops)))
    for i in order:
        text = ocr_image(_prepare_ocr_image(crops[i]))
        if (len(text) >= MIN_CAPTION_CHARS
                and has_arabic(text)
                and not _is_spaced_single_letters(text)):
            return text, i
    return "", None


def _judge_ocr_rows(rows: list[dict], frame_dir: Path) -> list[dict]:
    """Ask the VLM to correct OCR rows using the frame crops as evidence."""
    if not ENABLE_OCR_LLM_JUDGE or not rows:
        return rows

    cleaned: list[dict] = []
    changed = 0
    for start in range(0, len(rows), OCR_JUDGE_MAX_FRAMES):
        chunk = rows[start:start + OCR_JUDGE_MAX_FRAMES]
        content: list[dict] = [
            {"type": "text", "text": OCR_JUDGE_PROMPT},
            {"type": "text", "text": json.dumps(chunk, ensure_ascii=False)},
        ]
        for row in chunk:
            frame_path = frame_dir / row["frame"]
            if frame_path.exists():
                content.append({
                    "type": "text",
                    "text": (
                        f"Frame {row['frame']} at ts={row['ts']}: "
                        f"noisy OCR hint is {json.dumps(row['text'], ensure_ascii=False)}"
                    ),
                })
                content.append({"type": "text", "text": "Full frame:"})
                content.append({
                    "type": "image_url",
                    "image_url": {"url": _img_data_url(_prepare_judge_image(frame_path))},
                })
                content.append({"type": "text", "text": "Caption crop:"})
                content.append({
                    "type": "image_url",
                    "image_url": {"url": _img_data_url(_prepare_judge_crop(frame_path))},
                })
                enhanced = _prepare_judge_enhanced_crop(frame_path)
                if enhanced is not None:
                    content.append({"type": "text", "text": "Enhanced caption crop:"})
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": _img_data_url(enhanced)},
                    })
        try:
            raw = _chat_completion_content(content, max_tokens=OCR_MAX_TOKENS)
        except OcrServerError as e:
            print(f"  [judge] failed: {e} - using raw OCR rows")
            cleaned.extend(chunk)
            continue

        judged = _extract_json_array(raw)
        if not judged or len(judged) != len(chunk):
            print("  [judge] invalid JSON/row count - using raw OCR rows")
            cleaned.extend(chunk)
            continue

        by_frame = {r["frame"]: r for r in chunk}
        for original, candidate in zip(chunk, judged):
            frame = candidate.get("frame", original["frame"])
            base = by_frame.get(frame, original)
            text = _clean(str(candidate.get("text", "")))
            has_caption = bool(text) and len(text) >= MIN_CAPTION_CHARS and has_arabic(text)
            row = {
                "frame": base["frame"],
                "ts": base["ts"],
                "text": text if has_caption else "",
                "has_caption": has_caption,
                "original_text": original.get("text", ""),
            }
            if row["text"] != original["text"]:
                changed += 1
            cleaned.append(row)

    kept = [r for r in cleaned if r["has_caption"]]
    print(f"  [judge] cleaned {changed} row(s), kept {len(kept)}/{len(cleaned)}")
    return cleaned


def ocr_frames(
    video: Path,
    speech: list[tuple[float, float]] | None = None,
    max_frames: int | None = None,
) -> list[dict]:
    """OCR sampled frames of a video.

    If `speech` is given, only frames whose timestamp falls inside a
    speech region are sent to the model; frames during silence are
    deleted without OCR (wasted work otherwise - their text would be
    discarded by attach_ocr anyway). Pass None to OCR every frame.

    Returns one dict per OCR'd frame inside speech that produced a caption:
        {"frame": name, "ts": float, "text": str, "has_caption": bool}

    Blank OCR results are used only as control signals. Before captions start,
    four blank frames skip the current speech segment. After captions start,
    four blank frames close the current speech segment so the final audio can
    end at the last captioned frame. Blank rows are not written to ocr.jsonl.
    A server/network failure (OcrServerError) is retried once, then treated as
    a blank frame without deleting already-captioned evidence.
    """
    check_server()  # fail fast, once, before doing any work
    results: list[dict] = []
    frames = sample_frames(video, max_frames=max_frames)
    debug_path = FRAMES / video.stem / "ocr.jsonl"

    def speech_region_index(ts: float) -> int | None:
        if speech is None:
            return 0
        for i, (s, e) in enumerate(speech):
            if s <= ts < e:
                return i
        return None

    skipped_silence = 0
    skipped_leading_blank_segments = 0
    skipped_after_captions = 0
    skipped_after_video_stop = 0
    stop_after_region: int | None = None
    region_state: dict[int, dict] = {}
    # Sticky preferred caption band per video: once a crop succeeds, try it
    # first on later frames to (a) cut OCR calls 4x in the steady state and
    # (b) avoid earlier bands hallucinating garbage Arabic before the
    # correct band is reached.
    preferred_crop_idx: int | None = None
    with open(debug_path, "w", encoding="utf-8") as debug:
        for ts, frame in frames:
            region = speech_region_index(ts)
            if region is None:
                _delete_frame_if_configured(frame)
                skipped_silence += 1
                continue
            if stop_after_region is not None and region > stop_after_region:
                _delete_frame_if_configured(frame)
                skipped_after_video_stop += 1
                continue
            state = region_state.setdefault(
                region, {
                    "seen_caption": False,
                    "leading_blank_run": 0,
                    "trailing_blank_run": 0,
                    "closed": False,
                }
            )
            if state["closed"]:
                _delete_frame_if_configured(frame)
                skipped_after_captions += 1
                continue

            try:
                raw, won_idx = ocr_frame(frame, preferred_crop_idx)
            except OcrServerError as e:
                # Transient: retry once, then keep the frame and skip.
                print(f"  [ocr] server error on {frame.name}: {e} - retrying")
                try:
                    raw, won_idx = ocr_frame(frame, preferred_crop_idx)
                except OcrServerError as e2:
                    print(f"  [ocr] retry failed on {frame.name}: {e2} "
                          "- keeping frame, skipping")
                    raw, won_idx = "", None

            text = raw if (len(raw) >= MIN_CAPTION_CHARS
                           and has_arabic(raw)) else ""
            if text and won_idx is not None:
                preferred_crop_idx = won_idx
            if not text:
                if state["seen_caption"]:
                    state["trailing_blank_run"] += 1
                    if state["trailing_blank_run"] >= MAX_TRAILING_BLANK_FRAMES:
                        state["closed"] = True
                        _delete_frame_if_configured(frame)
                    else:
                        _delete_frame_if_configured(frame)
                    continue

                state["leading_blank_run"] += 1
                _delete_frame_if_configured(frame)
                if state["leading_blank_run"] >= MAX_LEADING_BLANK_FRAMES:
                    state["closed"] = True
                    skipped_leading_blank_segments += 1
                    if STOP_VIDEO_AFTER_BLANK_LEADING_SEGMENT:
                        stop_after_region = region
                continue

            state["seen_caption"] = True
            state["leading_blank_run"] = 0
            state["trailing_blank_run"] = 0
            row = {
                "frame": frame.name,
                "ts": round(ts, 3),
                "text": text,
                "has_caption": True,
            }
            results.append(row)

    results = _postprocess_ocr_rows(_judge_ocr_rows(results, FRAMES / video.stem))
    with open(debug_path, "w", encoding="utf-8") as debug:
        for row in results:
            debug.write(json.dumps(row, ensure_ascii=False) + "\n")

    captioned = sum(1 for r in results if r["has_caption"])
    print(f"  [ocr] {captioned}/{len(results)} captioned speech frames "
          f"({skipped_silence} skipped during silence, "
          f"{skipped_leading_blank_segments} blank-leading segments skipped, "
          f"{skipped_after_video_stop} skipped after video caption stop, "
          f"{skipped_after_captions} skipped after captions) -> {debug_path}")
    return results
