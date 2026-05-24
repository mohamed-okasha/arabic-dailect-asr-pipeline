"""Audio extraction and silence-based segmentation via ffmpeg."""
import re
import subprocess
from pathlib import Path

from config import (
    AUDIO, SAMPLE_RATE, SILENCE_NOISE_DB, SILENCE_MIN_LEN, SPEECH_PAD,
)


def extract_wav(video: Path) -> Path:
    """Extract a mono 16kHz wav from a video. Returns the wav path."""
    out = AUDIO / f"{video.stem}.wav"
    cmd = [
        "ffmpeg", "-y", "-i", str(video),
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        str(out),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return out


def media_duration(path: Path) -> float:
    """Return media duration in seconds via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(proc.stdout.strip())


_SIL_START = re.compile(r"silence_start: ([\d.]+)")
_SIL_END = re.compile(r"silence_end: ([\d.]+)")


def detect_speech_regions(wav: Path) -> list[tuple[float, float]]:
    """Run silencedetect (VAD) and invert it into (start, end) speech regions.

    Each region is padded outward by SPEECH_PAD seconds and clamped to the
    media bounds, so word onsets/offsets aren't clipped. Padding can make
    adjacent regions touch; that's fine - they stay separate segments.
    """
    cmd = [
        "ffmpeg", "-i", str(wav),
        "-af", f"silencedetect=noise={SILENCE_NOISE_DB}dB:d={SILENCE_MIN_LEN}",
        "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    log = proc.stderr

    sil_starts = [float(m) for m in _SIL_START.findall(log)]
    sil_ends = [float(m) for m in _SIL_END.findall(log)]
    total = media_duration(wav)

    # Build silence intervals, then invert to get speech.
    silences: list[tuple[float, float]] = []
    for i, s in enumerate(sil_starts):
        e = sil_ends[i] if i < len(sil_ends) else total
        silences.append((s, e))

    speech: list[tuple[float, float]] = []
    cursor = 0.0
    for s, e in silences:
        if s > cursor:
            speech.append((cursor, s))
        cursor = max(cursor, e)
    if cursor < total:
        speech.append((cursor, total))

    # Pad each region and clamp to [0, total].
    padded = [
        (max(0.0, s - SPEECH_PAD), min(total, e + SPEECH_PAD))
        for s, e in speech
    ]
    return padded


def cut_clip(wav: Path, start: float, end: float, out: Path) -> Path:
    """Extract [start, end] from wav into a new wav file."""
    cmd = [
        "ffmpeg", "-y", "-i", str(wav),
        "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
        "-ac", "1", "-ar", str(SAMPLE_RATE), str(out),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return out
