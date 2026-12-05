"""
scrapers/post_quality.py

Cheap, text-only checks that catch caption/hashtag noise before it can reach
trend scoring. No models, no network, no heavy imports — pure functions.

What these checks can and cannot do
  They catch hashtag stuffing, hashtag-only captions, and copy-pasted captions
  reposted across accounts. They CANNOT tell whether a caption describes the
  video: a publisher who writes a plausible plain-words caption over unrelated
  footage passes every check here. That is why trend confirmation also requires
  several independent accounts (confirming_accounts) rather than trusting any
  single post. Seeing the media itself is a later, separate layer.

All thresholds are uncalibrated starting values — tune them on real Apify
output (see config.INSTAGRAM_*).
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable, List, Optional, Sequence, Set

_HASHTAG_RE = re.compile(r"#(\w+)", re.UNICODE)
_MENTION_RE = re.compile(r"@\w+", re.UNICODE)
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
# Letters only, 2+ long: digits, emoji and punctuation don't count as words.
_WORD_RE = re.compile(r"[^\W\d_]{2,}", re.UNICODE)
_NON_LETTER_RE = re.compile(r"[^\w\s]|\d|_", re.UNICODE)


def extract_hashtags(text: str, explicit: Optional[Iterable[str]] = None) -> Set[str]:
    """All distinct hashtags (lower-case, no '#') from the caption plus any explicit list."""
    tags = {m.group(1).lower() for m in _HASHTAG_RE.finditer(text or "")}
    for tag in explicit or []:
        t = str(tag).strip().lstrip("#").lower()
        if t:
            tags.add(t)
    return tags


def strip_markup(text: str) -> str:
    """Remove hashtags, @mentions and URLs; keep line breaks, collapse other spaces."""
    text = _URL_RE.sub(" ", text or "")
    text = _HASHTAG_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def body_word_count(text: str) -> int:
    """Number of real words once hashtags, mentions and URLs are removed."""
    return len(_WORD_RE.findall(strip_markup(text)))


def stuffing_quality(n_hashtags: int, body_words: int, max_trusted_hashtags: int = 8) -> float:
    """
    Quality multiplier in [0.05, 1.0] for a caption.

      1.0   a normal caption with a handful of tags
      lower many more tags than the trusted maximum, a near-empty body,
            or more hashtags than words
    """
    q = 1.0
    if n_hashtags > max_trusted_hashtags:
        q *= max(0.3, 1.0 - 0.07 * (n_hashtags - max_trusted_hashtags))
    if body_words < 3:
        q *= 0.4
    elif n_hashtags > body_words:
        q *= 0.6
    return max(0.05, min(1.0, q))


def normalise_for_dedupe(text: str) -> str:
    """Lower-case letters-only form of a caption body, used to spot copy-pasted captions."""
    body = strip_markup(text).lower()
    body = _NON_LETTER_RE.sub(" ", body)
    return " ".join(body.split())


def find_duplicate_posts(
    caption_bodies: Sequence[str],
    engagement: Sequence[float],
    min_words: int = 4,
) -> Set[int]:
    """
    Indices to drop because another post carries the same caption.

    Posts sharing an identical (normalised) caption of at least `min_words`
    words are copies — repost farms, or one post surfaced under several
    hashtags. Only the highest-engagement copy is kept.
    """
    groups = defaultdict(list)
    for i, body in enumerate(caption_bodies):
        norm = normalise_for_dedupe(body)
        if len(norm.split()) >= min_words:
            groups[norm].append(i)

    drop: Set[int] = set()
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        keep = max(idxs, key=lambda i: engagement[i])
        drop.update(i for i in idxs if i != keep)
    return drop


def confirming_accounts(
    signals: Iterable,
    min_quality: float,
    min_relevance: float,
) -> int:
    """
    Number of DISTINCT accounts with a trustworthy, on-topic post among `signals`.

    A signal counts if it has an owner, its quality is at least `min_quality`,
    and — when a relevance score was computed — it is at least `min_relevance`.
    One account counts once however many posts it has, so a single account can
    never confirm a topic by itself.
    """
    owners: Set[str] = set()
    for s in signals:
        raw = getattr(s, "raw_data", None) or {}
        owner = (raw.get("owner") or "").strip().lower()
        if not owner:
            continue
        if getattr(s, "quality", 1.0) < min_quality:
            continue
        relevance = raw.get("relevance")
        if relevance is not None and relevance < min_relevance:
            continue
        owners.add(owner)
    return len(owners)


def split_title_body(clean_text: str, fallback: str = "") -> tuple:
    """First non-empty line as title (<=120 chars), the rest as body (<=500 chars)."""
    lines: List[str] = [ln for ln in clean_text.split("\n") if ln.strip()]
    if not lines:
        return fallback[:120], ""
    return lines[0][:120], "\n".join(lines[1:])[:500]
