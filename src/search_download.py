"""Discover and download videos with yt-dlp.

yt-dlp's TikTok hashtag/tag extractor is broken upstream, so discovery
uses two sources that still work, merged and deduped:

  1. A URL list file (one video URL per line). Any yt-dlp-supported site
     works here, e.g. TikTok videos and YouTube / YouTube Shorts links.
  2. Creator profile pages, enumerated by yt-dlp.

Note: TikTok now requires browser impersonation. This needs the
`curl_cffi` package installed (`pip install "yt-dlp[default]"`).
"""
import json
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from config import (
    RAW, URL_LIST_FILE, CREATOR_PROFILES, MAX_VIDEOS_PER_PROFILE,
    MIN_DURATION, MAX_DURATION, COOKIES_FROM_BROWSER,
)


def _cookie_args(url: str | None = None) -> list[str]:
    """yt-dlp cookie args. TikTok needs browser cookies to avoid blocks;
    other sites (e.g. YouTube) don't, and passing them only adds the
    Chrome-must-be-closed hassle, so cookies are scoped to TikTok URLs.
    When url is None (profile listing) cookies are applied, since that
    path is TikTok-only.
    """
    if not COOKIES_FROM_BROWSER:
        return []
    if url is not None and "tiktok.com" not in urlparse(url).netloc:
        return []
    return ["--cookies-from-browser", COOKIES_FROM_BROWSER]


def _profile_url(username: str) -> str:
    return f"https://www.tiktok.com/{username.lstrip('@').join(('@', ''))}"


def read_url_list() -> list[str]:
    """Read video URLs from URL_LIST_FILE. Missing file -> empty list."""
    if not URL_LIST_FILE.exists():
        print(f"[info] no URL list at {URL_LIST_FILE}")
        return []
    urls = []
    for line in URL_LIST_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            urls.append(line)
    print(f"[info] {len(urls)} URLs from {URL_LIST_FILE.name}")
    return urls


def list_profile_videos(username: str, limit: int) -> list[str]:
    """Return up to `limit` video URLs from a creator's profile page."""
    cmd = [
        "yt-dlp",
        "--flat-playlist",
        "--dump-json",
        "--playlist-end", str(limit),
        *_cookie_args(),
        _profile_url(username),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[warn] profile '{username}' listing failed: "
              f"{proc.stderr.strip()[:200]}")
        return []
    urls = []
    for line in proc.stdout.splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        url = entry.get("url") or entry.get("webpage_url")
        if url:
            urls.append(url)
    print(f"[info] {len(urls)} URLs from profile {username}")
    return urls


def discover() -> list[str]:
    """Collect candidate video URLs from all sources, deduped (order kept)."""
    seen: set[str] = set()
    ordered: list[str] = []
    sources = read_url_list()
    for username in CREATOR_PROFILES:
        sources += list_profile_videos(username, MAX_VIDEOS_PER_PROFILE)
    for url in sources:
        if url not in seen:
            seen.add(url)
            ordered.append(url)
    return ordered


def download(url: str, out_dir: Path) -> Path | None:
    """Download one video; return the saved path or None if skipped/failed.

    Works for any yt-dlp-supported site (TikTok, YouTube, YouTube Shorts).
    Cookies are applied only for TikTok. Output is remuxed to mp4 so the
    downstream ffmpeg steps see a consistent container.
    """
    out_tmpl = str(out_dir / "%(id)s.%(ext)s")
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--match-filter", f"duration >= {MIN_DURATION} & duration <= {MAX_DURATION}",
        "--remux-video", "mp4",
        "--print", "after_move:filepath",
        *_cookie_args(url),
        "-o", out_tmpl,
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[warn] download failed {url}: {proc.stderr.strip()[:160]}")
        return None
    path = proc.stdout.strip().splitlines()
    if not path:
        return None  # filtered out by duration
    return Path(path[-1])


def run() -> list[Path]:
    """Discover and download all videos. Returns saved video paths."""
    urls = discover()
    print(f"[discover] {len(urls)} unique candidate videos")
    saved: list[Path] = []
    for url in urls:
        path = download(url, RAW)
        if path and path.exists():
            print(f"[ok] {path.name}")
            saved.append(path)
    print(f"[done] downloaded {len(saved)} videos")
    return saved


if __name__ == "__main__":
    run()
