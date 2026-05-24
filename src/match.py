"""Attach OCR'd caption frames to VAD speech segments.

The pipeline is VAD-driven: silencedetect defines speech segments
(start, end). For each segment we collect every OCR frame whose timestamp
falls inside it. Blank frames are used to decide whether to drop or trim
the segment; captioned frames provide the transcript and preview frames.
"""
from config import (
    MIN_SEGMENT_DUR, MAX_SEGMENT_DUR, OCR_SAMPLE_INTERVAL,
    MAX_LEADING_BLANK_FRAMES, DROP_LEADING_TITLE_FRAME,
)


def _norm(text: str) -> str:
    """Normalize enough to detect repeated captions in adjacent frames."""
    return " ".join(text.split())


def _tokens(text: str) -> set[str]:
    """Tokenize for rough caption containment checks."""
    return {t for t in _norm(text).split() if t}


def _join_distinct(words: list[str]) -> str:
    """Join caption words in order, collapsing consecutive duplicates."""
    out: list[str] = []
    for w in words:
        w = _norm(w)
        if w and (not out or _norm(out[-1]) != w):
            out.append(w)
    return " ".join(out)


def _dedupe_caption_rows(rows: list[dict]) -> list[dict]:
    """Keep the first row of each consecutive repeated caption."""
    deduped: list[dict] = []
    last = ""
    for row in rows:
        text = _norm(row.get("text", ""))
        if not text:
            continue
        if text == last:
            continue
        deduped.append(row)
        last = text
    return deduped


def _looks_like_leading_title(first: dict, second: dict) -> bool:
    """Detect a title card before the first real spoken subtitle.

    Example: first frame reads "كيف تضيف اللوقو Lr", then the real subtitle
    sequence starts with "كيف". The first text is readable, but using it as
    speech transcript incorrectly labels audio that has not happened yet.
    """
    first_text = _norm(first.get("text", ""))
    second_text = _norm(second.get("text", ""))
    if not first_text or not second_text:
        return False

    first_tokens = _tokens(first_text)
    second_tokens = _tokens(second_text)
    if len(first_tokens) < 3:
        return False
    if len(first_text) < len(second_text) * 1.5:
        return False

    if second_text in first_text:
        return True
    if not second_tokens:
        return False
    overlap = len(first_tokens & second_tokens) / len(second_tokens)
    return overlap >= 0.8


def _drop_leading_title_frame(rows: list[dict]) -> list[dict]:
    """Remove a likely cover/title caption before subtitle alignment."""
    if not DROP_LEADING_TITLE_FRAME or len(rows) < 2:
        return rows
    if _looks_like_leading_title(rows[0], rows[1]):
        return rows[1:]
    return rows


def attach_ocr(
    speech: list[tuple[float, float]],
    ocr_rows: list[dict],
) -> list[dict]:
    """Pair VAD speech segments with the OCR frames inside each.

    speech:    (start, end) regions from silencedetect.
    ocr_rows:  per-frame dicts {"frame", "ts", "text", "has_caption"}
               from ocr_frames().

    Returns one dict per kept segment:
        {"start", "end", "text", "frames": [frame names], "ts_list": [...]}
    """
    segments: list[dict] = []
    for s_start, s_end in speech:
        dur = s_end - s_start
        if dur < MIN_SEGMENT_DUR:
            continue
        seg_end = min(s_end, s_start + MAX_SEGMENT_DUR)

        inside = [r for r in ocr_rows if s_start <= r["ts"] < seg_end]
        inside.sort(key=lambda r: r["ts"])
        if not inside:
            continue  # no OCR'd frames in this segment

        captioned = [r for r in inside if r.get("text")]
        if not captioned:
            continue  # no caption text in this segment -> nothing to train on

        first_caption_index = inside.index(captioned[0])
        if first_caption_index >= MAX_LEADING_BLANK_FRAMES:
            continue

        captioned = _drop_leading_title_frame(captioned)
        if not captioned:
            continue

        unique_captioned = _dedupe_caption_rows(captioned)
        if not unique_captioned:
            continue

        half_frame = OCR_SAMPLE_INTERVAL / 2.0
        trimmed_start = max(s_start, captioned[0]["ts"] - half_frame)
        last_caption_ts = captioned[-1].get("end_ts", captioned[-1]["ts"])
        trimmed_end = min(seg_end, last_caption_ts + half_frame)
        if trimmed_end - trimmed_start < MIN_SEGMENT_DUR:
            continue

        segments.append({
            "start": trimmed_start,
            "end": trimmed_end,
            "text": _join_distinct([r["text"] for r in unique_captioned]),
            "frames": [r["frame"] for r in unique_captioned],
            "ts_list": [r["ts"] for r in unique_captioned],
            "vad_start": s_start,
            "vad_end": seg_end,
        })
    return segments
