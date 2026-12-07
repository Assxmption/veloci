"""Read a public web page as text, safely.

Every hop (including redirects) must be a public http(s) address; the body is
size-capped, only text-like content types are accepted, and scripts/styles are
dropped. Pages are fetched DIRECTLY — never through a third-party reader proxy —
so the URLs you look at are not shared with anyone else.
"""

from __future__ import annotations

import html
from html.parser import HTMLParser
from typing import Callable, Dict, Optional
from urllib.parse import urljoin, urlsplit

import httpx

from safety.urls import UnsafeURL, normalize_public_http_url, resolve_public_addresses

MAX_BYTES = 2_000_000
MAX_REDIRECTS = 3
TIMEOUT_SECONDS = 15.0
USER_AGENT = "veloci-reader/1.0 (+public pages only)"
_TEXT_TYPES = ("text/html", "application/xhtml+xml", "text/plain", "application/xml", "text/xml", "application/json")


class FetchError(RuntimeError):
    pass


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "template", "svg", "head"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ""
        self._in_title = False
        self._skip_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if tag in self._SKIP and tag != "head":
            self._skip_depth += 1
        if tag in {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in self._SKIP and tag != "head" and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip_depth:
            self.parts.append(data)


def html_to_text(markup: str) -> Dict[str, str]:
    p = _TextExtractor()
    p.feed(markup)
    lines = [" ".join(html.unescape(l).split()) for l in "".join(p.parts).splitlines()]
    return {"title": " ".join(p.title.split()), "text": "\n".join(l for l in lines if l)}


def fetch_public_text(
    url: str,
    *,
    client: Optional[httpx.Client] = None,
    resolver: Callable[[str, int], list] = resolve_public_addresses,
) -> Dict[str, str]:
    """Return {"url", "title", "text"} for a public page, or raise FetchError/UnsafeURL."""
    current = normalize_public_http_url(url)
    own = client is None
    http = client or httpx.Client(timeout=TIMEOUT_SECONDS, follow_redirects=False,
                                  headers={"User-Agent": USER_AGENT})
    try:
        for _ in range(MAX_REDIRECTS + 1):
            parts = urlsplit(current)
            resolver(parts.hostname or "", parts.port or (443 if parts.scheme == "https" else 80))
            with http.stream("GET", current) as r:
                if r.status_code in (301, 302, 303, 307, 308):
                    loc = r.headers.get("location")
                    if not loc:
                        raise FetchError("redirect without a location")
                    current = normalize_public_http_url(urljoin(current, loc))
                    continue
                if r.status_code != 200:
                    raise FetchError(f"HTTP {r.status_code}")
                ctype = r.headers.get("content-type", "").split(";")[0].strip().lower()
                if ctype and ctype not in _TEXT_TYPES:
                    raise FetchError(f"not a text page ({ctype})")
                body = bytearray()
                for chunk in r.iter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_BYTES:
                        raise FetchError(f"page larger than {MAX_BYTES} bytes")
                charset = r.encoding or "utf-8"
            text = bytes(body).decode(charset, errors="replace")
            out = html_to_text(text) if "html" in ctype or "xml" in ctype or not ctype else {"title": "", "text": text}
            return {"url": current, **out}
        raise FetchError(f"more than {MAX_REDIRECTS} redirects")
    finally:
        if own:
            http.close()


__all__ = ["fetch_public_text", "html_to_text", "FetchError", "UnsafeURL"]
