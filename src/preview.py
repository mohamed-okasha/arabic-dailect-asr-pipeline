"""Tiny local web page to preview the extracted dataset.

Reads data/dataset/segments.jsonl and serves one row per VAD speech
segment: the start/end timing, the audio clip (playable so you can hear
exactly that segment), every frame whose timestamp falls inside it, and
the Arabic caption text OCR'd from those frames - so you can compare what
was heard against what was read.

    python src/preview.py        # serve at http://127.0.0.1:7000
    python src/preview.py 8001   # custom port

It is a read-only static server rooted at the project directory, so the
relative paths in segments.jsonl resolve directly.
"""
import html
import json
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from config import ROOT, DATASET, FRAMES

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 7000
SEG_FILE = DATASET / "segments.jsonl"


def _load_segments() -> list[dict]:
    if not SEG_FILE.exists():
        return []
    rows = []
    for line in SEG_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _rel(path) -> str:
    """Path relative to project root, for use as a URL."""
    return str(path.relative_to(ROOT)).replace("\\", "/")


def build_page() -> str:
    segments = _load_segments()
    rows_html = []
    for i, seg in enumerate(segments, 1):
        audio_url = _rel(DATASET / "clips" / seg["audio_file"])
        start, end = float(seg["start"]), float(seg["end"])
        dur = float(seg.get("duration", end - start))
        frames = seg.get("frames", [])
        ts_list = seg.get("ts_list", [])

        thumbs = []
        for fname, fts in zip(frames, ts_list):
            furl = _rel(FRAMES / seg["source"] / fname)
            thumbs.append(f"""
              <figure class="thumb">
                <img src="/{furl}" loading="lazy"
                     alt="{html.escape(fname)}">
                <figcaption>{float(fts):.2f}s</figcaption>
              </figure>""")
        thumbs_html = "".join(thumbs) or "<span class='noframe'>no frames</span>"

        rows_html.append(f"""
        <div class="seg">
          <div class="meta">
            <span class="idx">#{i}</span>
            <span class="src">{html.escape(seg["source"])}</span>
            <span class="time">{start:.2f}s &ndash; {end:.2f}s
              ({dur:.2f}s)</span>
          </div>
          <div class="body">
            <div class="frames">{thumbs_html}</div>
            <div class="right">
              <div class="text" dir="rtl">{html.escape(seg["text"])}</div>
              <audio controls preload="none" src="/{audio_url}"></audio>
              <div class="files">{html.escape(seg["audio_file"])} &middot;
                {len(frames)} frame(s)</div>
            </div>
          </div>
        </div>""")

    body = "\n".join(rows_html) or "<p>No segments yet. Run the pipeline.</p>"
    return f"""<!doctype html>
<html lang="ar">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ASR dataset preview</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 0;
           background: #f4f4f5; color: #18181b; }}
    header {{ padding: 16px 24px; background: #18181b; color: #fafafa; }}
    header h1 {{ margin: 0; font-size: 18px; }}
    header span {{ color: #a1a1aa; font-size: 13px; }}
    .wrap {{ max-width: 920px; margin: 0 auto; padding: 24px 16px; }}
    .seg {{ background: #fff; border: 1px solid #e4e4e7; border-radius: 10px;
           margin-bottom: 16px; overflow: hidden; }}
    .meta {{ display: flex; gap: 12px; align-items: center;
            padding: 8px 14px; background: #fafafa;
            border-bottom: 1px solid #e4e4e7; font-size: 13px; }}
    .idx {{ font-weight: 700; }}
    .src {{ color: #71717a; }}
    .time {{ margin-left: auto; color: #3f3f46;
            font-variant-numeric: tabular-nums; }}
    .body {{ display: flex; gap: 14px; padding: 14px; }}
    .frames {{ display: flex; flex-wrap: wrap; gap: 6px; width: 230px;
              flex-shrink: 0; }}
    .thumb {{ margin: 0; }}
    .thumb img {{ width: 72px; height: 72px; object-fit: cover;
                 border-radius: 4px; background: #000; display: block; }}
    .thumb figcaption {{ font-size: 10px; color: #71717a; text-align: center;
                        font-variant-numeric: tabular-nums; }}
    .noframe {{ font-size: 12px; color: #a1a1aa; }}
    .right {{ flex: 1; display: flex; flex-direction: column; gap: 10px; }}
    .text {{ font-size: 22px; line-height: 1.5; }}
    audio {{ width: 100%; }}
    .files {{ font-size: 11px; color: #a1a1aa; font-family: monospace; }}
  </style>
</head>
<body>
  <header>
    <h1>Arabic-dialect ASR &mdash; dataset preview</h1>
    <span>{len(segments)} segments from {SEG_FILE.name}</span>
  </header>
  <div class="wrap">
    {body}
  </div>
</body>
</html>"""


class Handler(SimpleHTTPRequestHandler):
    """Static file server that renders the preview page at '/'."""

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            page = build_page().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return
        super().do_GET()


def main():
    handler = partial(Handler, directory=str(ROOT))
    server = ThreadingHTTPServer(("127.0.0.1", PORT), handler)
    print(f"[preview] http://127.0.0.1:{PORT}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[preview] stopped")


if __name__ == "__main__":
    main()
