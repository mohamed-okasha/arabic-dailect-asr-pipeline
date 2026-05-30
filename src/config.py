"""Central configuration for the Arabic-dialect ASR data pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"          # downloaded source videos
AUDIO = DATA / "audio"      # extracted full-video wavs
FRAMES = DATA / "frames"    # sampled frames for OCR
DATASET = DATA / "dataset"  # final HF audiofolder output
# Keep sampled frame files for auditing/debugging even when OCR skips them or
# they are not used by a final segment. Set False to save disk space.
KEEP_DEBUG_FRAMES = True

for _p in (RAW, AUDIO, FRAMES, DATASET):
    _p.mkdir(parents=True, exist_ok=True)
# --- Search / download ---
# yt-dlp's TikTok hashtag/tag extractor is currently broken upstream
# ("No working app info is available"), so discovery is split into two
# sources that DO work, merged and deduped:
#
#   1. URL_LIST_FILE - a text file with one TikTok video URL per line
#      (blank lines and lines starting with '#' are ignored). Collect
#      these however you like (browsing a hashtag manually, etc).
#   2. CREATOR_PROFILES - TikTok usernames whose profile pages yt-dlp
#      enumerates for recent videos.
URL_LIST_FILE = DATA / "urls.txt"
CREATOR_PROFILES = []  # e.g. ["@some_tunisian_creator", "@some_libyan_creator"]
MAX_VIDEOS_PER_PROFILE = 30
# Browser to pull TikTok login cookies from, e.g. "chrome", "firefox",
# "safari", "edge". TikTok increasingly blocks anonymous scraping, so a
# logged-in session is usually required. Set to None to disable.
COOKIES_FROM_BROWSER = "chrome"
# Skip clips shorter/longer than this (seconds).
MIN_DURATION = 3
MAX_DURATION = 180

# --- Audio / VAD ---
SAMPLE_RATE = 16000
# Voice-activity detection via ffmpeg silencedetect. A region quieter than
# SILENCE_NOISE_DB for at least SILENCE_MIN_LEN seconds counts as silence;
# everything else is speech. Lower (more negative) noise dB = stricter
# about what counts as silence. TikTok audio is loud/compressed, so -30 dB
# with a short 0.35 s gap separates utterances without over-splitting.
SILENCE_NOISE_DB = -30
SILENCE_MIN_LEN = 0.35
# Pad each detected speech segment outward by this many seconds so word
# onsets/offsets aren't clipped by an aggressive silence boundary.
SPEECH_PAD = 0.15

# --- OCR / caption sampling ---
# Sample one frame every N seconds to detect caption changes.
OCR_SAMPLE_INTERVAL = 0.25
# OCR runs on Gemma 4 E2B (multimodal) served by a local Unsloth Studio
# instance, called over its OpenAI-compatible HTTP API. Start the server
# separately with: unsloth studio -H 0.0.0.0 -p 8888
# The raw GGUF in plain llama-server decodes to empty strings (tokenizer
# metadata bug), so we rely on Unsloth Studio's serving path instead.
OCR_API_BASE = "http://127.0.0.1:8888/v1"
OCR_API_KEY = "sk-unsloth-02dd681f0e44903528dc0ef5fe5e7339"
OCR_MODEL = "unsloth/gemma-4-E2B-it-GGUF"
# Gemma 4 emits a <think>...</think> reasoning block before the answer;
# the budget must be large enough to finish thinking AND emit the caption.
OCR_MAX_TOKENS = 1024
OCR_TIMEOUT = 240  # seconds per request
# Caption regions: fractions of frame height to crop. Reels place captions
# near the top, center, or lower-middle. OCR tries these bands in order before
# treating a frame as blank.
CAPTION_CROPS = [
    (0.10, 0.30),  # top overlay captions, e.g. "توا"
    (0.35, 0.75),  # oversized center captions that span mid-frame (e.g. "هاذو")
    (0.30, 0.58),  # centered captions
    (0.55, 0.78),  # lower overlay captions, e.g. "هاكو"
    (0.70, 0.90),  # lower-third single-word captions, e.g. "طرق"
    (0.0, 1.0),    # full-frame fallback for creators whose captions sit
                   # outside the bands above (e.g. mid-chest overlays)
]
# Backward-compatible default used by single-crop debug helpers.
CAPTION_CROP = CAPTION_CROPS[0]
# Min OCR text length to count as a real caption.
MIN_CAPTION_CHARS = 2
# Optional OCR image preprocessing. Comment this line or set False to disable.
ENABLE_OCR_PREPROCESSING = False
# "light" preserves letter shapes: upscale + contrast + mild sharpen.
# "aggressive" does grayscale/adaptive threshold/morphology and can hurt
# colorful Arabic captions, so use it only when light/original fails.
OCR_PREPROCESSING_MODE = "light"
# Optional second LLM pass to clean OCR text / duplicates before alignment.
# Comment this line or set False to disable.
ENABLE_OCR_LLM_JUDGE = True
# Send an additional light-enhanced caption crop to the judge only. This does
# not change the raw OCR path, so it is safer for videos that already work.
ENABLE_JUDGE_ENHANCED_CROP = True
# Limit each judge request so the multimodal context does not get too large.
OCR_JUDGE_MAX_FRAMES = 24

# --- Segments ---
# Speech segments shorter than MIN_SEGMENT_DUR are dropped (too short to
# be a useful utterance); longer than MAX_SEGMENT_DUR are clamped.
MIN_SEGMENT_DUR = 0.6
MAX_SEGMENT_DUR = 15.0
# If the caption does not appear within this many sampled frames from the
# beginning of a speech segment, drop the segment instead of trusting a late
# caption to label earlier audio.
MAX_LEADING_BLANK_FRAMES = 5
# If a later speech segment starts with MAX_LEADING_BLANK_FRAMES blank OCR
# frames, assume this reel stopped showing captions and skip all remaining
# segments/frames for this video.
STOP_VIDEO_AFTER_BLANK_LEADING_SEGMENT = True
# After captions have started in a speech segment, stop OCR-ing the rest of
# that segment after this many consecutive blank caption frames.
MAX_TRAILING_BLANK_FRAMES = 5
# Some videos begin with a title card or cover caption before the spoken
# subtitles. If the first caption looks like a longer title containing the
# next caption, skip it and start alignment from the next frame.
DROP_LEADING_TITLE_FRAME = True
