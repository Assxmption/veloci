"""
scrapers/twitter_scraper.py

Twitter/X scraper — official API v2 only, live data only.

Earlier versions fell back to public Nitter mirrors (all shut down) and then to
Google News headlines relabelled as Twitter signals with a flat placeholder
score. Neither is X data, so both are gone: this scraper either returns real
tweets from the official recent-search endpoint or raises a clear error saying
why it couldn't. It never substitutes anything.

Access reality (X API, 2024-2026):
  - Free tier: no read/search access  -> this scraper reports "unavailable"
  - Basic tier and up: recent search works (needs TWITTER_BEARER_TOKEN)
Without a working token the Twitter engine contributes nothing to a cycle, and
the status/health output says so plainly.

Velocity: tweets from the last 3h are fetched; the ranker measures acceleration
from each tweet's real created_at, so no extra bookkeeping is needed here.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from loguru import logger

try:
    import tweepy
    HAS_TWEEPY = True
except ImportError:
    HAS_TWEEPY = False

from config import (
    TWITTER_BEARER_TOKEN, PLATFORM_TRUST, TWITTER_MAX_RESULTS, TWITTER_LOOKBACK_HOURS,
)
from scrapers.base import BaseScraper, RawSignal

# After an access error (no credits / forbidden), don't hammer the API again
# for this long — it won't start working in the next few minutes.
UNAVAILABLE_COOLDOWN_SECONDS = 6 * 3600

# Local engagement floor. (The web-search operator `min_faves:` is NOT supported
# by the v2 API, so this is filtered after fetching.)
MIN_TWEET_ENGAGEMENT = 5


class TwitterUnavailable(RuntimeError):
    """The X API can't be used right now (no token, no read access, no credits)."""


class TwitterScraper(BaseScraper):
    def __init__(self):
        super().__init__(
            name="twitter_velocity",
            trust_weight=PLATFORM_TRUST["twitter_velocity"],
        )
        self._client: Optional["tweepy.Client"] = None
        self._unavailable_until: float = 0.0
        self._unavailable_reason: str = ""

    # ── access ────────────────────────────────────────────────────────────────

    def _get_client(self) -> "tweepy.Client":
        """Return a client, or raise TwitterUnavailable with the reason."""
        if not HAS_TWEEPY:
            raise TwitterUnavailable("tweepy is not installed (pip install tweepy)")
        if not TWITTER_BEARER_TOKEN:
            raise TwitterUnavailable("TWITTER_BEARER_TOKEN is not set")
        if time.monotonic() < self._unavailable_until:
            raise TwitterUnavailable(self._unavailable_reason)
        if self._client is None:
            self._client = tweepy.Client(
                bearer_token=TWITTER_BEARER_TOKEN, wait_on_rate_limit=False
            )
        return self._client

    def _note_access_error(self, err: Exception) -> None:
        text = str(err)
        if any(code in text for code in ("402", "403", "401", "Payment Required", "Forbidden", "Unauthorized")):
            self._unavailable_reason = (
                f"X API refused recent-search access ({text[:120]}). "
                "Recent search needs a paid (Basic+) plan."
            )
            self._unavailable_until = time.monotonic() + UNAVAILABLE_COOLDOWN_SECONDS

    async def health_check(self) -> bool:
        loop = asyncio.get_event_loop()

        def _probe() -> bool:
            try:
                client = self._get_client()
                client.search_recent_tweets(query="news lang:en -is:retweet", max_results=10)
                return True
            except TwitterUnavailable as e:
                logger.warning(f"[Twitter] unavailable: {e}")
            except Exception as e:
                self._note_access_error(e)
                logger.warning(f"[Twitter] health check failed: {e}")
            return False

        return await loop.run_in_executor(None, _probe)

    # ── scraping ──────────────────────────────────────────────────────────────

    async def scrape(self, niche: str, niche_config: dict) -> List[RawSignal]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._scrape_api, niche, niche_config)

    def _scrape_api(self, niche: str, niche_config: dict) -> List[RawSignal]:
        client = self._get_client()  # raises TwitterUnavailable -> visible failure
        signals: List[RawSignal] = []

        queries = list(dict.fromkeys(
            niche_config.get("twitter_queries", [])[:4]
            + niche_config.get("seed_keywords", [])[:2]
        ))[:5]

        lookback = max(1, min(TWITTER_LOOKBACK_HOURS, 6))
        start_time = datetime.now(timezone.utc) - timedelta(hours=lookback)
        attempts = failures = 0

        for term in queries:
            attempts += 1
            try:
                response = client.search_recent_tweets(
                    query=f"{term} lang:en -is:retweet (has:hashtags OR has:links)",
                    max_results=min(TWITTER_MAX_RESULTS, 100),
                    tweet_fields=["created_at", "public_metrics", "entities", "lang", "author_id"],
                    start_time=start_time,
                )
            except Exception as e:
                failures += 1
                self._note_access_error(e)
                if "429" in str(e) or "TooManyRequests" in str(e):
                    logger.warning(f"[Twitter] rate limited on '{term}'; stopping early")
                    break
                logger.warning(f"[Twitter] query '{term}' failed: {e}")
                continue

            for tweet in response.data or []:
                sig = self._tweet_to_signal(tweet, niche, term)
                if sig:
                    signals.append(sig)

        if attempts and failures == attempts:
            raise TwitterUnavailable(
                self._unavailable_reason or f"all {attempts} X API queries failed"
            )

        logger.info(f"[Twitter] {len(signals)} signals for niche={niche}")
        return signals

    def _tweet_to_signal(self, tweet, niche: str, query_term: str) -> Optional[RawSignal]:
        try:
            text = (tweet.text or "").strip()
            created = tweet.created_at
            if not text or created is None:
                return None  # no real publish time -> not usable

            metrics = tweet.public_metrics or {}
            likes = metrics.get("like_count", 0)
            retweets = metrics.get("retweet_count", 0)
            if likes + retweets < MIN_TWEET_ENGAGEMENT:
                return None

            entities = getattr(tweet, "entities", None) or {}
            hashtags = [h.get("tag", "") for h in entities.get("hashtags", []) if h.get("tag")]

            published_at = created.astimezone(timezone.utc).replace(tzinfo=None)
            return RawSignal(
                platform="twitter_velocity",
                platform_trust=self.trust_weight,
                source_id=str(tweet.id),
                url=f"https://twitter.com/i/web/status/{tweet.id}",
                title=text[:280],
                hashtags=hashtags,
                keywords=[query_term],
                score=likes,
                comments=metrics.get("reply_count", 0),
                shares=retweets,
                views=metrics.get("impression_count", 0),
                published_at=published_at,
                niche=niche,
                raw_data={"query_term": query_term, "author_id": str(getattr(tweet, "author_id", "")),
                          "source": "x_api_v2"},
            )
        except Exception as e:
            logger.debug(f"[Twitter] tweet_to_signal error: {e}")
            return None
