"""
scrapers/youtube_transcript.py

Video metadata and subtitle text for ONE YouTube video, via the pinned `yt-dlp`
package. No browser, no login, no cookies, no API key.

Safety choices:
  - the target must be an 11-char video id or a youtube.com / youtu.be URL
    (parsed host match, so look-alike hosts are rejected);
  - yt-dlp is started as `python -m yt_dlp` with an ARGUMENT LIST (no shell),
    a timeout, an isolated temp directory and a scrubbed environment;
  - it is told not to read browser cookies, config files or plugins;
  - output is parsed as data only; nothing from the video is ever executed.
"""

from __future__ import annotations

import html
import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional

from safety.secrets import scrub_secrets
from safety.urls import host_matches

_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_VTT_TIME = re.compile(
    r"^(?:\d{2,}:)?\d{2}:\d{2}\.\d{3}[ \t]+-->[ \t]+(?:\d{2,}:)?\d{2}:\d{2}\.\d{3}(?:[ \t]|$)"
)
_TAG = re.compile(r"<[^>]+>")
DEFAULT_LANGS = "en,en-orig,hi,ta,te"
MAX_TEXT_CHARS = 200_000
TIMEOUT_SECONDS = 120


class TranscriptError(RuntimeError):
    pass


def video_url(target: str) -> str:
    """Canonical watch URL for an id or a youtube link; raises TranscriptError otherwise."""
    t = str(target or "").strip()
    if _VIDEO_ID.match(t):
        return f"https://www.youtube.com/watch?v={t}"
    cand = t if "://" in t else f"https://{t}"
    if host_matches(cand, "youtube.com", "youtu.be"):
        return cand
    raise TranscriptError("target must be a YouTube link or an 11-character video id")


def vtt_to_text(vtt: str) -> str:
    """WebVTT -> plain lines (timing, tags and immediate repeats removed)."""
    out: List[str] = []
    in_cue = False
    for line in vtt.splitlines():
        s = line.strip()
        if not s:
            in_cue = False
            continue
        if _VTT_TIME.match(s):
            in_cue = True
            continue
        if not in_cue:
            continue
        s = html.unescape(_TAG.sub("", s)).strip()
        if s and (not out or out[-1] != s):
            out.append(s)
    return "\n".join(out)


def _clean_env() -> Dict[str, str]:
    """Only what yt-dlp needs to run; none of our API keys or cookies are passed on."""
    keep = ("PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "TEMP", "TMP", "LANG",
            "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR",
            "REQUESTS_CA_BUNDLE")
    return {k: v for k, v in os.environ.items() if k in keep}


def _argv(*args: str) -> List[str]:
    return [
        sys.executable, "-m", "yt_dlp",
        "--ignore-config", "--no-plugin-dirs", "--no-cookies-from-browser",
        "--no-warnings", "--no-playlist",
        *args,
    ]


def _run(argv: List[str], cwd: Optional[str] = None, timeout: int = TIMEOUT_SECONDS) -> str:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout, cwd=cwd, env=_clean_env(),
                              stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise TranscriptError(f"yt-dlp timed out after {timeout}s") from None
    except FileNotFoundError:
        raise TranscriptError("yt-dlp is not installed (pip install -r requirements.txt)") from None
    if proc.returncode != 0:
        raise TranscriptError(scrub_secrets((proc.stderr or proc.stdout or "yt-dlp failed").strip()[-400:]))
    return proc.stdout


def read_video(target: str, langs: str = DEFAULT_LANGS) -> Dict[str, object]:
    """Return {"url", "title", "channel", "upload_date", "views", "lang", "transcript"}.

    `transcript` is "" when the video has no captions in the requested languages.
    """
    url = video_url(target)
    meta = json.loads(_run(_argv("--dump-json", "--skip-download", url)).strip().splitlines()[-1])

    transcript, lang = "", None
    wanted = [x.strip() for x in langs.split(",") if x.strip()]
    with tempfile.TemporaryDirectory(prefix="veloci-subs-") as tmp:
        try:
            _run(_argv("--skip-download", "--write-subs", "--write-auto-subs",
                       "--sub-langs", ",".join(wanted), "--sub-format", "vtt",
                       "-o", "%(id)s.%(ext)s", url), cwd=tmp)
        except TranscriptError:
            pass  # metadata alone is still useful
        files = [f for f in os.listdir(tmp) if f.endswith(".vtt")]
        if files:
            def rank(name: str) -> int:
                code = name.rsplit(".", 2)[-2] if name.count(".") >= 2 else ""
                return wanted.index(code) if code in wanted else len(wanted)
            best = min(files, key=rank)
            lang = best.rsplit(".", 2)[-2] if best.count(".") >= 2 else None
            with open(os.path.join(tmp, best), encoding="utf-8", errors="replace") as fh:
                transcript = vtt_to_text(fh.read())[:MAX_TEXT_CHARS]
    return {
        "url": meta.get("webpage_url") or url,
        "title": meta.get("title"),
        "channel": meta.get("channel") or meta.get("uploader"),
        "upload_date": meta.get("upload_date"),
        "views": meta.get("view_count"),
        "lang": lang,
        "transcript": transcript,
    }
