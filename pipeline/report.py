"""
pipeline/report.py

Turns a finished cycle into something a person can read: the ranked trends, the
actual trending reels / posts / videos behind each one (with links), and a flat
"top posts per platform" view that also includes standouts that didn't land in a
multi-source trend.

Pure functions over TrendCluster / RawSignal objects — no network, no models —
so the report is testable and reflects only what the scrapers really returned.
If an engine delivered nothing, the report says so (engines section) rather than
papering over it.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional

PLATFORM_LABELS = {
    "instagram_reels": "Instagram",
    # Report-only sections: Instagram split by format, equal length each.
    "instagram_reels:reels": "Instagram Reels",
    "instagram_reels:posts": "Instagram Posts",
    "reddit_rising": "Reddit (rising)",
    "reddit_hot": "Reddit (hot)",
    "youtube_trending": "YouTube (trending chart)",
    "youtube_search": "YouTube (new videos)",
    "twitter_velocity": "X / Twitter",
    "google_trends_rising": "Google Trends",
    "news_rss": "News (RSS)",
    "news_api": "News (NewsAPI)",
    "gdelt": "News (GDELT)",
}

# Platforms whose items are individual pieces of social content a person could
# watch or read, as opposed to search-interest readings.
POST_PLATFORMS = (
    "instagram_reels", "reddit_rising", "reddit_hot", "youtube_trending",
    "youtube_search", "twitter_velocity",
)


def _age_hours(signal, now: datetime) -> Optional[float]:
    t = signal.published_at
    if t is None:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return max((now - t).total_seconds() / 3600.0, 0.0)


def _kind(signal) -> str:
    """Human label for what the item is (reel, post, video, ...)."""
    p = signal.platform
    if p == "instagram_reels":
        ctype = str(signal.raw_data.get("content_type", "")).lower()
        return "Reel/video" if ctype == "video" else "Post"
    return {
        "reddit_rising": "Post", "reddit_hot": "Post",
        "youtube_trending": "Video", "youtube_search": "Video",
        "twitter_velocity": "Tweet",
    }.get(p, "Item")


def post_entry(signal, now: Optional[datetime] = None) -> dict:
    """One trending item, flattened for display/JSON."""
    now = now or datetime.now(timezone.utc)
    age = _age_hours(signal, now)
    # Views count 1/100th of an interaction (same weighting the Instagram
    # scraper uses), so a reel with few likes but huge plays still ranks.
    interactions = signal.score + signal.comments + signal.shares + signal.views * 0.01
    return {
        "platform": signal.platform,
        "platform_label": PLATFORM_LABELS.get(signal.platform, signal.platform),
        "kind": _kind(signal),
        "title": (signal.title or "").strip().replace("\n", " ")[:140],
        "url": signal.url,
        "author": (signal.raw_data.get("owner") or signal.raw_data.get("channel")
                   or signal.raw_data.get("subreddit") or ""),
        "views": signal.views,
        "likes": signal.score,
        "comments": signal.comments,
        "shares": signal.shares,
        "age_hours": round(age, 1) if age is not None else None,
        # Weighted interactions per hour since posting (age floored at 1h so a
        # brand-new post with 3 likes doesn't outrank an established one).
        "per_hour": round(interactions / max(age, 1.0), 1) if age is not None else None,
        "quality": round(signal.quality, 2),
        "provenance": signal.provenance,
    }


def _sort_key(entry: dict):
    # Fast-growing first; undated items (no per_hour) last.
    return (entry["per_hour"] is not None, entry["per_hour"] or 0.0, entry["likes"])


def _ig_format(entry: dict) -> Optional[str]:
    """'reels' / 'posts' for an Instagram entry, None for any other platform."""
    if entry["platform"] != "instagram_reels":
        return None
    return "reels" if entry["kind"] == "Reel/video" else "posts"


def _pick_balanced(entries: List[dict], limit: int) -> List[dict]:
    """
    Top `limit` entries by pace, except Instagram reels and posts get equal
    weight: when both formats exist, the Instagram slots are split evenly
    (reels' view counts must not crowd posts out, or the reverse).
    """
    entries = sorted(entries, key=_sort_key, reverse=True)
    picked = entries[:limit]
    ig = [e for e in picked if _ig_format(e)]
    reels = [e for e in entries if _ig_format(e) == "reels"]
    posts = [e for e in entries if _ig_format(e) == "posts"]
    if ig and reels and posts:
        slots = len(ig)
        n_reels = (slots + 1) // 2
        n_posts = slots - n_reels
        n_reels = min(n_reels, len(reels))
        n_posts = min(slots - n_reels, len(posts))
        n_reels = min(slots - n_posts, len(reels))
        chosen = reels[:n_reels] + posts[:n_posts]
        others = [e for e in picked if not _ig_format(e)]
        picked = sorted(others + chosen, key=_sort_key, reverse=True)
    return picked


def build_report(
    niche: str,
    clusters: Iterable,
    signals: Iterable,
    scraper_status: Optional[Dict[str, dict]] = None,
    posts_per_trend: int = 5,
    top_per_platform: int = 8,
    now: Optional[datetime] = None,
    established: Optional[Iterable] = None,
    relevant_urls: Optional[set] = None,
) -> dict:
    now = now or datetime.now(timezone.utc)
    clusters = list(clusters)
    signals = list(signals)
    # None = no topic filter; otherwise only on-topic posts reach the top lists.
    off_topic = 0
    if relevant_urls is not None:
        kept = [s for s in signals if s.url in relevant_urls]
        off_topic = len(signals) - len(kept)
        signals = kept

    in_trend_urls = {s.url for c in clusters for s in c.sources if s.url}

    trends = []
    for rank, c in enumerate(clusters, 1):
        posts = [post_entry(s, now) for s in c.sources if s.platform in POST_PLATFORMS]
        other = sorted({PLATFORM_LABELS.get(s.platform, s.platform)
                        for s in c.sources if s.platform not in POST_PLATFORMS})
        trends.append({
            "rank": rank,
            "tier": c.tier,
            "score": round(c.composite_score, 3),
            "topic": c.topic,
            "keywords": list(c.keywords[:6]),
            "platforms": sorted({PLATFORM_LABELS.get(p, p) for p in c.platforms}),
            "confirmed_by_search_or_news": other,
            "signal_count": len(c.sources),
            "velocity": round(c.velocity_score, 2),
            "cross_platform": round(c.cross_platform_score, 2),
            "posts": _pick_balanced(posts, posts_per_trend),
        })

    established_out = []
    for c in established or []:
        posts = [post_entry(s, now) for s in c.sources if s.platform in POST_PLATFORMS]
        established_out.append({
            "topic": c.topic,
            "keywords": list(c.keywords[:6]),
            "platforms": sorted({PLATFORM_LABELS.get(p, p) for p in c.platforms}),
            "signal_count": len(c.sources),
            "engagement": round(c.engagement_potential, 2),
            "velocity": round(c.velocity_score, 2),
            "posts": _pick_balanced(posts, posts_per_trend),
        })

    top_posts: Dict[str, List[dict]] = {}
    for platform in POST_PLATFORMS:
        entries = [post_entry(s, now) for s in signals if s.platform == platform]
        entries = [e for e in entries if e["per_hour"] is not None]
        entries.sort(key=_sort_key, reverse=True)
        for e in entries:
            e["in_a_trend"] = e["url"] in in_trend_urls
        if platform == "instagram_reels":
            # Reels and posts ranked separately, same number of each.
            for fmt in ("reels", "posts"):
                part = [e for e in entries if _ig_format(e) == fmt]
                if part:
                    top_posts[f"instagram_reels:{fmt}"] = part[:top_per_platform // 2 or 1]
        elif entries:
            top_posts[platform] = entries[:top_per_platform]

    engines = {}
    for name, st in (scraper_status or {}).items():
        engines[name] = {
            "signals": st.get("signals", 0),
            "status": ("skipped" if st.get("skipped") else
                       "failed" if st.get("error") else
                       "ok" if st.get("signals", 0) else "ok, nothing found"),
            "detail": st.get("error") or "",
        }

    return {
        "niche": niche,
        "generated_at": now.isoformat(),
        "total_signals": len(signals),
        "engines": engines,
        "trends": trends,
        "established": established_out,
        "off_topic_posts_hidden": off_topic,
        "top_posts": top_posts,
    }


# ─── RENDERING ────────────────────────────────────────────────────────────────

def _fmt_num(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _post_line(e: dict) -> str:
    stats = []
    if e["views"]:
        stats.append(f"{_fmt_num(e['views'])} views")
    if e["likes"]:
        stats.append(f"{_fmt_num(e['likes'])} likes")
    if e["comments"]:
        stats.append(f"{_fmt_num(e['comments'])} comments")
    age = f"{e['age_hours']}h ago" if e["age_hours"] is not None else "age unknown"
    pace = f", {e['per_hour']}/h" if e["per_hour"] is not None else ""
    who = f" by {e['author']}" if e["author"] else ""
    return (f"- **{e['platform_label']} {e['kind']}**{who}: {e['title'] or '(no text)'}\n"
            f"  {', '.join(stats) or 'no stats'} — {age}{pace}\n  {e['url']}")


def render_markdown(report: dict) -> str:
    out: List[str] = []
    out.append(f"# Trending now — {report['niche']}")
    out.append(f"_Generated {report['generated_at']} — {report['total_signals']} live signals collected_\n")

    out.append("## Engines this cycle")
    if report["engines"]:
        for name, e in report["engines"].items():
            detail = f" — {e['detail']}" if e["detail"] else ""
            out.append(f"- {name}: **{e['status']}** ({e['signals']} signals){detail}")
    else:
        out.append("- (no engine status recorded)")
    out.append("")

    out.append("## Trends")
    if not report["trends"]:
        out.append("No trend met the bar this cycle (no cluster of several agreeing signals). "
                   "That is a real result, not a fallback.\n")
    for t in report["trends"]:
        out.append(f"### {t['rank']}. [{t['tier'].upper()}] {t['topic']}  (score {t['score']})")
        out.append(f"Keywords: {', '.join(t['keywords']) or '-'} · Platforms: {', '.join(t['platforms'])} "
                   f"· {t['signal_count']} signals · velocity {t['velocity']} · cross-platform {t['cross_platform']}")
        if t["confirmed_by_search_or_news"]:
            out.append(f"Also seen in: {', '.join(t['confirmed_by_search_or_news'])}")
        out.extend(_post_line(p) for p in t["posts"]) if t["posts"] else out.append("(no individual posts — confirmed by search/news only)")
        out.append("")

    if report.get("established"):
        out.append("## Established topics (large, but not accelerating right now)")
        out.append("_Not trends: several accounts and high engagement, but no recent surge._\n")
        for t in report["established"]:
            out.append(f"### {t['topic']}")
            out.append(f"Keywords: {', '.join(t['keywords']) or '-'} · Platforms: {', '.join(t['platforms'])} "
                       f"· {t['signal_count']} signals · engagement {t['engagement']} · velocity {t['velocity']}")
            out.extend(_post_line(p) for p in t["posts"])
            out.append("")

    out.append("## Fastest-growing posts per platform (live, not only those in a trend)")
    if not report["top_posts"]:
        out.append("None — no platform returned dated posts this cycle.")
    for platform, entries in report["top_posts"].items():
        out.append(f"\n### {PLATFORM_LABELS.get(platform, platform)}")
        for e in entries:
            tag = "" if e.get("in_a_trend") else "  _(not part of a multi-source trend)_"
            out.append(_post_line(e) + tag)
    if report.get("off_topic_posts_hidden"):
        out.append(f"\n_{report['off_topic_posts_hidden']} collected posts were judged off-topic "
                   f"for this niche and left out of the lists above._")
    return "\n".join(out) + "\n"
