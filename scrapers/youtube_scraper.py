"""
scrapers/youtube_scraper.py

YouTube Data API v3 scraper.

Two signal types, both real videos with real statistics:
  1. Trending videos (chart=mostPopular) — per region, per category
     → tells us what's already breaking through            (youtube_trending)
  2. Search results from the last 48h for niche keywords, with view/like
     counts fetched in a second call
     → catches content before it hits trending             (youtube_search)

(An autocomplete signal used to be mixed in with a placeholder score; it was
static seed-keyword suggestions, not a trend, so it was removed.)

Free tier: 10,000 units/day
  - videos.list costs 1 unit
  - search.list costs 100 units
  - We use budget-aware fetching to stay under quota

Budget per niche cycle (units):
  - Trending: up to 3 regions x 2 categories x 1 unit            =   6
  - Search:   3 terms x 100 units, + 3 stats lookups x 1 unit    = 303
  A 30-minute schedule over 3 niches is ~14,500 units/day — over the 10,000
  free quota. Run fewer niches/terms or a longer interval if quota runs out;
  the scraper raises a clear error rather than returning partial junk.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from googleapiclient.discovery import build
from loguru import logger

from config import YOUTUBE_API_KEY, PLATFORM_TRUST, YOUTUBE_TRENDING_REGIONS
from scrapers.base import BaseScraper, RawSignal


# YouTube category IDs relevant to most niches
CATEGORY_MAP = {
    "tech_ai":       ["28", "26"],   # Science & Tech, Howto
    "finance":       ["25", "22"],   # News, People & Blogs
    "entertainment": ["24", "10"],   # Entertainment, Music
    "lifestyle":     ["22", "26"],   # People & Blogs, Howto
}


class YoutubeScraper(BaseScraper):
    """
    Scrapes YouTube trending videos and keyword-based search results.
    Also queries the YouTube autocomplete endpoint for real-time intent signals.
    """

    def __init__(self):
        super().__init__(
            name="youtube_trending",
            trust_weight=PLATFORM_TRUST["youtube_trending"],
        )
        self._client = None

    def _get_client(self):
        if self._client is None:
            self._client = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
        return self._client

    async def health_check(self) -> bool:
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: self._get_client().videos().list(
                    part="id", chart="mostPopular", regionCode="US", maxResults=1
                ).execute()
            )
            return True
        except Exception as e:
            logger.error(f"[YouTube] health_check failed: {e}")
            return False

    async def scrape(self, niche: str, niche_config: dict) -> List[RawSignal]:
        if not YOUTUBE_API_KEY:
            raise RuntimeError("YOUTUBE_API_KEY is not set")
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self._scrape_sync, niche, niche_config
        )

    def _scrape_sync(self, niche: str, niche_config: dict) -> List[RawSignal]:
        yt = self._get_client()
        signals: List[RawSignal] = []
        # The niche's own YouTube categories win; the built-in map is only a
        # fallback. (A niche without an entry used to get Entertainment and fill
        # the batch with unrelated viral clips.)
        categories = niche_config.get("youtube_categories") or CATEGORY_MAP.get(niche, ["25"])
        regions = niche_config.get("youtube_region_codes", ["US", "IN"])[:3]
        search_terms = niche_config.get("youtube_search_terms", [])[:3]
        attempts = failures = 0

        # ── TRENDING VIDEOS (chart=mostPopular) ────────────────────────────────
        for region in regions:
            for cat_id in categories[:2]:  # Limit categories to save quota
                attempts += 1
                try:
                    resp = yt.videos().list(
                        part="snippet,statistics,contentDetails",
                        chart="mostPopular",
                        regionCode=region,
                        videoCategoryId=cat_id,
                        maxResults=25,
                    ).execute()

                    for item in resp.get("items", []):
                        sig = self._item_to_signal(item, niche, region)
                        if sig:
                            signals.append(sig)
                except Exception as e:
                    failures += 1
                    logger.warning(f"[YouTube] trending failed region={region} cat={cat_id}: {e}")

        # ── KEYWORD SEARCH (last 48h, then real statistics) ────────────────────
        published_after = (
            datetime.now(timezone.utc) - timedelta(hours=48)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        for term in search_terms:
            attempts += 1
            try:
                resp = yt.search().list(
                    part="snippet",
                    q=term,
                    type="video",
                    order="date",
                    maxResults=25,
                    publishedAfter=published_after,
                ).execute()
                ids = [
                    it.get("id", {}).get("videoId", "")
                    for it in resp.get("items", [])
                ]
                ids = [i for i in ids if i]
                if not ids:
                    continue
                # search.list carries no statistics; one cheap videos.list call
                # (1 unit) fetches them so these videos have real engagement.
                stats = yt.videos().list(
                    part="snippet,statistics,contentDetails",
                    id=",".join(ids),
                ).execute()
                for item in stats.get("items", []):
                    sig = self._item_to_signal(
                        item, niche, region="", platform="youtube_search",
                        trust=self.trust_weight * 0.85, search_term=term,
                    )
                    if sig:
                        signals.append(sig)
            except Exception as e:
                failures += 1
                logger.warning(f"[YouTube] search failed term='{term}': {e}")

        if attempts and failures == attempts:
            raise RuntimeError(
                f"YouTube API failed all {attempts} requests (quota exhausted or key invalid?)"
            )
        logger.info(f"[YouTube] {len(signals)} signals for niche={niche}")
        return signals

    def _item_to_signal(
        self, item: dict, niche: str, region: str,
        platform: str = "youtube_trending", trust: Optional[float] = None,
        search_term: str = "",
    ) -> Optional[RawSignal]:
        try:
            snippet = item.get("snippet", {})
            stats = item.get("statistics", {})
            title = snippet.get("title", "")
            if not title:
                return None

            tags = snippet.get("tags", []) or []
            published_str = snippet.get("publishedAt", "")
            if not published_str:
                return None  # no real publish time -> not usable
            published_at = datetime.fromisoformat(
                published_str.replace("Z", "+00:00")
            ).astimezone(timezone.utc).replace(tzinfo=None)

            return RawSignal(
                platform=platform,
                platform_trust=trust if trust is not None else self.trust_weight,
                source_id=item["id"],
                url=f"https://youtube.com/watch?v={item['id']}",
                title=title,
                body=snippet.get("description", "")[:500],
                keywords=([search_term] if search_term else []) + tags[:10],
                score=int(stats.get("likeCount", 0)),
                comments=int(stats.get("commentCount", 0)),
                views=int(stats.get("viewCount", 0)),
                published_at=published_at,
                niche=niche,
                raw_data={
                    "channel": snippet.get("channelTitle"),
                    "region": region,
                    "category_id": snippet.get("categoryId"),
                    "duration": item.get("contentDetails", {}).get("duration"),
                    "search_term": search_term,
                },
            )
        except Exception as e:
            logger.debug(f"[YouTube] _item_to_signal error: {e}")
            return None
