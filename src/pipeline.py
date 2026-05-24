"""End-to-end pipeline: search -> download -> extract -> VAD -> OCR -> dataset.

VAD-driven: ffmpeg silencedetect defines speech segments (start, end).
OCR is run on frames inside each speech segment; alignment trims the
audio to the first/last captioned frame, drops segments where captions
start too late, and deduplicates repeated caption frames.

Output is a HuggingFace audiofolder at data/dataset/:
    data/dataset/clips/<video>_<idx>.wav
    data/dataset/metadata.csv    (columns: file_name,transcription,source,start,end)
    data/dataset/segments.jsonl  (per-segment: start, end, text, frames, ...)

Frames not used by any kept segment are deleted.
"""
import csv
import json
import argparse
import sys
import traceback
from pathlib import Path

from config import RAW, FRAMES, DATASET, KEEP_DEBUG_FRAMES
from search_download import run as search_download
import audio
import ocr
from match import attach_ocr


def process_video(
    video: Path,
    clips_dir: Path,
    max_frames_per_video: int | None = None,
) -> list[dict]:
    """Process one video into VAD segments with OCR text. Returns rows."""
    print(f"\n[video] {video.name}")

    wav = audio.extract_wav(video)
    speech = audio.detect_speech_regions(wav)
    print(f"  {len(speech)} speech segments (VAD)")
    if not speech:
        print("  [skip] no speech detected")
        return []

    ocr_rows = ocr.ocr_frames(
        video, speech=speech, max_frames=max_frames_per_video
    )
    if not ocr_rows:
        print("  [skip] no Arabic captions detected")
        return []

    segments = attach_ocr(speech, ocr_rows)
    if not segments:
        print("  [skip] no speech segment overlaps a caption")
        return []

    rows = []
    used_frames: set[str] = set()
    for idx, seg in enumerate(segments):
        name = f"{video.stem}_{idx:03d}.wav"
        audio.cut_clip(wav, seg["start"], seg["end"], clips_dir / name)
        used_frames.update(seg["frames"])
        rows.append({
            "file_name": f"clips/{name}",
            "audio_file": name,
            "transcription": seg["text"],
            "source": video.stem,
            "frames": seg["frames"],
            "ts_list": seg["ts_list"],
            "start": round(seg["start"], 3),
            "end": round(seg["end"], 3),
            "vad_start": round(seg.get("vad_start", seg["start"]), 3),
            "vad_end": round(seg.get("vad_end", seg["end"]), 3),
        })

    if not KEEP_DEBUG_FRAMES:
        # Drop any surviving frames that don't back a kept segment.
        frame_dir = FRAMES / video.stem
        for f in frame_dir.glob("f_*.jpg"):
            if f.name not in used_frames:
                f.unlink(missing_ok=True)

    frame_note = "debug frames kept" if KEEP_DEBUG_FRAMES else f"{len(used_frames)} frames kept"
    print(f"  [ok] {len(rows)} segments, {frame_note}")
    return rows


def run(
    skip_download: bool = False,
    max_frames_per_video: int | None = None,
):
    clips_dir = DATASET / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    # Fail fast if the OCR server is unreachable, instead of letting every
    # video error out and producing a confusingly-empty dataset.
    try:
        ocr.check_server()
    except ocr.OcrServerError as e:
        print(f"\n[fatal] {e}")
        sys.exit(2)

    if skip_download:
        videos = sorted(p for p in RAW.iterdir() if p.is_file())
    else:
        videos = search_download()

    all_rows: list[dict] = []
    for video in videos:
        try:
            all_rows.extend(process_video(
                video,
                clips_dir,
                max_frames_per_video=max_frames_per_video,
            ))
        except Exception:
            print(f"  [error] {video.name}")
            traceback.print_exc()

    # HF audiofolder metadata.csv (only the columns HF needs).
    meta = DATASET / "metadata.csv"
    with open(meta, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["file_name", "transcription", "source", "start", "end"]
        )
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row[k] for k in writer.fieldnames})

    # Full per-segment record: VAD start/end, OCR text, and the frames
    # (with timestamps) the text was read from.
    seg_path = DATASET / "segments.jsonl"
    with open(seg_path, "w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps({
                "source": row["source"],
                "audio_file": row["audio_file"],
                "start": row["start"],
                "end": row["end"],
                "vad_start": row["vad_start"],
                "vad_end": row["vad_end"],
                "duration": round(row["end"] - row["start"], 3),
                "text": row["transcription"],
                "frames": row["frames"],
                "ts_list": row["ts_list"],
            }, ensure_ascii=False) + "\n")

    print(f"\n[done] {len(all_rows)} segments -> {meta}")
    print(f"[done] per-segment records -> {seg_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Process videos already in data/raw without downloading.",
    )
    parser.add_argument(
        "--max-frames-per-video",
        type=int,
        default=None,
        help="Debug only: OCR at most this many sampled frames per video.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(
        skip_download=args.skip_download,
        max_frames_per_video=args.max_frames_per_video,
    )
