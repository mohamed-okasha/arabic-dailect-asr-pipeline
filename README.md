# Arabic-dialect ASR data pipeline

Builds a labelled audio dataset for training Arabic-dialect ASR
(Tunisian, Libyan, etc.) by mining short videos that have **burned-in
Arabic captions**. The captions provide the transcript; ffmpeg VAD
provides the speech segmentation; an Arabic-aware vision-language model
OCRs the captions.

Output is a HuggingFace `audiofolder` dataset: per-utterance `.wav`
clips plus a `metadata.csv` that maps each clip to its transcription.

## Pipeline

```
URLs / profiles  ->  yt-dlp  ->  raw video (.mp4)
                                       |
                            ffmpeg + silencedetect (VAD)
                                       |
                            speech segments (start, end)
                                       |
                            ffmpeg -> frames every 0.25 s
                                       |
                            OpenCV crop preprocessing
                                      |
                            Gemma 4 E2B (via Unsloth Studio)
                                       |
                            per-frame Arabic caption text
                                      |
                            LLM judge cleanup
                                       |
                            trim/dedupe OCR text -> VAD segments
                                       |
                            cut audio clips + write metadata
```

A segment is kept only if at least one frame inside its time span was
read as Arabic. If the first caption appears only after four blank
sampled frames, the whole segment is dropped. Otherwise the audio is cut
to the first and last captioned frame window, so trailing video/audio
with no on-screen transcription is removed. Consecutive frames with the
same OCR text are deduplicated before writing the transcript. Before OCR,
the caption crop can be converted to grayscale, sharpened, adaptive
thresholded, and cleaned with morphology. After OCR, an optional LLM judge
pass receives the rows plus their frame crops and fixes obvious OCR typos,
removes repeated words, removes duplicate/near-duplicate rows, and drops
title/cover rows. A generic cleanup pass then removes repeated words and
collapses adjacent near-duplicates before `ocr.jsonl` is written. A
leading title/cover frame is also skipped during alignment when it looks
like a longer title containing the next subtitle. After captions have
started, OCR stops probing the current speech segment after four
consecutive blank frames. If a later speech segment starts with four
blank caption frames, OCR assumes captions ended for that reel and skips
all later speech segments for that video. Blank OCR frames are used
internally for these stop/skip decisions, but are not written to
`ocr.jsonl`. Transient OCR-server failures are retried once, then treated
as blank OCR frames for the same stop/skip logic.

## Project layout

```
src/
  config.py          all tunables (tags, durations, OCR/VAD params, API)
  search_download.py yt-dlp: URL list + creator profiles, TikTok cookies
  audio.py           ffmpeg: extract wav, silencedetect speech regions, cut
  ocr.py             frame sampling + Gemma 4 OCR via Unsloth Studio HTTP API
  ocr_check.py       debug helper: OCR a single frame
  match.py           trim/dedupe OCR frames against VAD segments
  pipeline.py        orchestrator
  preview.py         local web page to audition the resulting segments

data/
  raw/               downloaded source videos
  audio/             full-video 16 kHz mono wavs
  frames/<video>/    sampled frames + ocr.jsonl debug log
  dataset/
    clips/           per-segment wavs (training data)
    metadata.csv     HF audiofolder manifest
  segments.jsonl   richer per-segment record (frames, timestamps, VAD times)
```

## Requirements

- macOS / Linux
- Python 3.10+
- `ffmpeg`, `ffprobe`, `yt-dlp` on `$PATH`
- TikTok works only with browser impersonation; install:
  `pip install "yt-dlp[default]" curl_cffi`
- **Unsloth Studio** running locally for OCR
  (Gemma 4 E2B multimodal GGUF)

Install Python deps:

```bash
pip install -r requirements.txt
```

## Running the OCR backend

The pipeline calls Unsloth Studio's OpenAI-compatible API for OCR. Start
it once and leave it running:

```bash
unsloth studio -H 0.0.0.0 -p 8888
```

It must be reachable at `http://127.0.0.1:8888` and serving
`unsloth/gemma-4-E2B-it-GGUF` (this is the default model name in
`config.py`). The API key is also set in `config.py`; replace it with
your own.

Why Unsloth Studio and not plain `llama-server`: the same GGUF served by
`llama-server` decodes to empty strings due to a tokenizer-metadata bug
in the model file. Unsloth Studio serves the same weights with a fixed
template and works correctly.

## Discovering videos

There are two sources, merged and deduped:

1. **`data/urls.txt`** - one TikTok / YouTube / YouTube-Shorts URL per
   line. Lines starting with `#` and blank lines are ignored. Any
   yt-dlp-supported site works.
2. **`CREATOR_PROFILES`** in `config.py` - TikTok usernames whose
   profile pages yt-dlp enumerates for recent videos.

TikTok's hashtag-listing extractor is currently broken upstream
(`No working app info is available`), so there's no automatic hashtag
search; collect URLs by browsing a hashtag manually and paste them into
`urls.txt`.

Cookies (`--cookies-from-browser chrome`, set via
`COOKIES_FROM_BROWSER` in `config.py`) are applied **only to TikTok**
URLs - YouTube doesn't need them and the Chrome cookie file gets locked
if Chrome is open.

## Running the pipeline

Download + process:

```bash
python src/pipeline.py
```

Re-process videos already in `data/raw/` without re-downloading:

```bash
python src/pipeline.py --skip-download
```

Debug OCR on only the first N sampled frames per video:

```bash
python src/pipeline.py --skip-download --max-frames-per-video 30
```

Output:

- `data/dataset/clips/*.wav` - per-segment audio
- `data/dataset/metadata.csv` - HF `audiofolder` manifest:
  `file_name,transcription,source,start,end`
- `data/dataset/segments.jsonl` - one line per segment with trimmed
  start/end, original `vad_start`/`vad_end`, duration, text, and the
  source frames / timestamps the text came from

Load it as a training dataset:

```python
from datasets import load_dataset
ds = load_dataset("audiofolder", data_dir="data/dataset")
```

## Previewing the dataset

After a pipeline run:

```bash
python src/preview.py
# http://127.0.0.1:7000
```

Each card shows one VAD speech segment: its start/end and duration, the
playable audio clip, every frame whose timestamp falls inside that
segment (with the frame's timestamp under it), and the OCR'd Arabic
text. Use this to audit dataset quality - hear the audio, compare
against the read caption.

## Debugging a single frame

OCR returning wrong/empty text on a particular frame? Test it directly:

```bash
python src/ocr_check.py data/frames/<video>/f_00004.jpg          # caption band
python src/ocr_check.py data/frames/<video>/f_00004.jpg --full   # whole frame
python src/ocr_check.py data/frames/<video>/f_00004.jpg --save   # save crop
```

If the caption band returns garbage but `--full` finds the text, your
`CAPTION_CROPS` in `config.py` may still be missing that creator's text
position. Captions sit in different bands per account.

## Knobs to tune (`config.py`)

| Setting | Meaning |
|---|---|
| `SEARCH_TAGS` (legacy) / `CREATOR_PROFILES` | discovery sources |
| `MIN_DURATION`, `MAX_DURATION` | duration filter (seconds) |
| `SILENCE_NOISE_DB` | what counts as silence for VAD (dB) |
| `SILENCE_MIN_LEN` | minimum silence gap to split utterances (s) |
| `SPEECH_PAD` | padding added to each speech segment (s) |
| `KEEP_DEBUG_FRAMES` | keep sampled frames on disk even when OCR skips them or they are unused |
| `OCR_SAMPLE_INTERVAL` | frame sampling rate for OCR (s) |
| `CAPTION_CROPS` / `CAPTION_CROP` | one or more (top, bottom) frame-height bands to OCR |
| `MIN_CAPTION_CHARS` | shortest OCR output to keep as caption |
| `ENABLE_OCR_PREPROCESSING` | enable OpenCV caption-crop preprocessing |
| `OCR_PREPROCESSING_MODE` | `light` preserves glyphs with upscale/contrast/sharpen; `aggressive` uses grayscale/threshold/morphology |
| `ENABLE_OCR_LLM_JUDGE` | enable second multimodal LLM pass to clean OCR rows |
| `OCR_JUDGE_MAX_FRAMES` | maximum rows/images per judge request |
| `MIN_SEGMENT_DUR`, `MAX_SEGMENT_DUR` | segment duration bounds (s) |
| `MAX_LEADING_BLANK_FRAMES` | drop a segment when captions start after this many blank sampled frames |
| `STOP_VIDEO_AFTER_BLANK_LEADING_SEGMENT` | stop OCR for the rest of a video after a blank-leading speech segment |
| `MAX_TRAILING_BLANK_FRAMES` | stop OCR for a segment after this many blank frames following captions |
| `DROP_LEADING_TITLE_FRAME` | skip an intro/title caption when it contains the next subtitle |
| `OCR_MAX_TOKENS` | Gemma's `<think>` block budget + answer |

## Known limitations

- TikTok hashtag enumeration is broken upstream; URLs must be supplied
  manually.
- `CAPTION_CROPS` is per-source. Different creators place captions in
  different bands; verify with `ocr_check.py` when adding new accounts.
- The OCR backend is a single-slot Unsloth Studio server. Throughput is
  one frame at a time; a long video can take many minutes.
- Auto-generated captions can lag the audio. VAD-driven segmentation
  mitigates this (audio timing is the ground truth) but offsets of
  a few hundred ms still occur.
- OCR misreads stylized/decorative fonts. Captions rendered in artistic
  or non-standard typefaces are frequently mis-transcribed.
- Static on-screen text that stays for the whole video can be picked up
  as a caption. The LLM-judge could be upgraded to a multimodal pass that
  receives the audio clip *plus* the frame and text (not just frame + text
  as today) and decides whether the output actually matches the speech.
- Throughput is slow and needs optimization.
