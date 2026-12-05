"""
scrapers/twitter_scraper.py

Twitter/X scraper — live X data only, from one of two real sources:

  1. Official API v2 (tweepy)  — if TWITTER_BEARER_TOKEN is set and the plan
     allows recent search (paid, Basic+).
  2. twscrape (open source: github.com/vladkens/twscrape) — free; drives X's
     own web GraphQL endpoints using the cookies of a THROWAWAY X account
     (X_COOKIES in .env). It gives two things:
       * X's real "what's trending" topics (trending / news / sport /
         entertainment tabs) with post counts, and
       * recent tweets for the niche's queries, with real timestamps and
         like / retweet / reply / view counts.

If neither works the scrape raises TwitterUnavailable with the reasons — it
never substitutes news headlines or placeholder data.

Caveats worth knowing
  - Scraping X with an account breaks X's terms of service; the account can be
    rate-limited or suspended. Use a throwaway account, never your main one.
  - twscrape depends on X's undocumented web API, which changes without notice;
    when it breaks, `pip install -U twscrape` is usually the fix.
  - twscrape sends anonymous usage telemetry by default; this module turns it
    off (TWS_TELEMETRY=0) before importing it.
  - Cookies expire / get revoked: re-copy auth_token and ct0 when you see
    "cookies rejected" in the engine status.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from loguru import logger

try:
    import tweepy
    HAS_TWEEPY = True
except ImportError:
    HAS_TWEEPY = False

# Must be set BEFORE twscrape is imported: it reads this to decide whether to
# phone home with usage statistics.
os.environ.setdefault("TWS_TELEMETRY", "0")
try:
    from twscrape import API as XAPI, AccountsPool as XAccountsPool
    HAS_TWSCRAPE = True
except ImportError:
    HAS_TWSCRAPE = False

from config import (
    TWITTER_BEARER_TOKEN, PLATFORM_TRUST, TWITTER_MAX_RESULTS, TWITTER_LOOKBACK_HOURS,
    X_COOKIES, X_ACCOUNT_NAME, X_ACCOUNTS_DB,
)
from scrapers.base import BaseScraper, RawSignal

# After an access error (no credits / forbidden), don't hammer the API again
# for this long — it won't start working in the next few minutes.
UNAVAILABLE_COOLDOWN_SECONDS = 6 * 3600

# Local engagement floor. (The web-search operator `min_faves:` is NOT supported
# by the v2 API, so this is filtered after fetching.)
MIN_TWEET_ENGAGEMENT = 5


# Which X "Trending" tab(s) to read for each niche (always includes "trending").
X_TREND_TABS = {
    "tech_ai": ["trending", "news"],
    "finance": ["trending", "news"],
    "entertainment": ["trending", "entertainment", "sport"],
}
X_TRENDS_PER_TAB = 25
X_TWEETS_PER_QUERY = 40
X_SCRAPE_TIMEOUT_SECONDS = 240

_POST_COUNT_RE = re.compile(r"([\d.,]+)\s*([KM]?)\s+(?:posts|tweets)", re.IGNORECASE)


def parse_post_count(text: str) -> int:
    """'34.5K posts' -> 34500, '1.2M posts' -> 1200000, anything else -> 0."""
    m = _POST_COUNT_RE.search(text or "")
    if not m:
        return 0
    try:
        n = float(m.group(1).replace(",", ""))
    except ValueError:
        return 0
    return int(n * {"": 1, "K": 1_000, "M": 1_000_000}[m.group(2).upper()])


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
        self._x_api = None            # twscrape API, created lazily
        self._x_cookies_loaded: str = ""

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
        """True if either the official API or the twscrape cookies work."""
        loop = asyncio.get_event_loop()

        def _probe_api() -> bool:
            try:
                self._get_client().search_recent_tweets(query="news lang:en -is:retweet", max_results=10)
                return True
            except TwitterUnavailable as e:
                logger.info(f"[Twitter] official API unavailable: {e}")
            except Exception as e:
                self._note_access_error(e)
                logger.info(f"[Twitter] official API check failed: {e}")
            return False

        if TWITTER_BEARER_TOKEN and await loop.run_in_executor(None, _probe_api):
            return True
        if X_COOKIES:
            try:
                api = await self._get_x_api()
                async for _ in api.trends("trending", limit=1):
                    return True
                return True  # authenticated, simply no trend returned
            except Exception as e:
                logger.warning(f"[Twitter] twscrape check failed: {self._describe_x_error(e)}")
        else:
            logger.warning("[Twitter] no credentials: set X_COOKIES (free, throwaway account) "
                           "or TWITTER_BEARER_TOKEN (paid API)")
        return False

    # ── scraping ──────────────────────────────────────────────────────────────

    async def scrape(self, niche: str, niche_config: dict) -> List[RawSignal]:
        reasons: List[str] = []
        loop = asyncio.get_event_loop()

        # 1. Official API (only if a token is configured)
        if TWITTER_BEARER_TOKEN:
            try:
                return await loop.run_in_executor(None, self._scrape_api, niche, niche_config)
            except TwitterUnavailable as e:
                reasons.append(f"official API: {e}")

        # 2. twscrape with a throwaway account's cookies (free)
        if X_COOKIES:
            try:
                return await asyncio.wait_for(
                    self._scrape_twscrape(niche, niche_config), X_SCRAPE_TIMEOUT_SECONDS
                )
            except asyncio.TimeoutError:
                reasons.append(f"twscrape: timed out after {X_SCRAPE_TIMEOUT_SECONDS}s "
                               "(account rate-limited?)")
            except TwitterUnavailable as e:
                reasons.append(f"twscrape: {e}")
        else:
            reasons.append("twscrape: X_COOKIES is not set")

        raise TwitterUnavailable("; ".join(reasons))

    # ── twscrape backend ──────────────────────────────────────────────────────

    async def _get_x_api(self):
        """Create the twscrape client and load the account cookies (once per change)."""
        if not HAS_TWSCRAPE:
            raise TwitterUnavailable("twscrape is not installed (pip install twscrape)")
        if self._x_api is None:
            pool = XAccountsPool(X_ACCOUNTS_DB)
            self._x_api = XAPI(pool, raise_when_no_account=True, wait_timeout=90)
        if self._x_cookies_loaded != X_COOKIES:
            try:
                await self._x_api.pool.add_account_cookies(X_ACCOUNT_NAME, X_COOKIES)
            except ValueError as e:
                raise TwitterUnavailable(f"X_COOKIES is invalid: {e}")
            self._x_cookies_loaded = X_COOKIES
        return self._x_api

    async def _scrape_twscrape(self, niche: str, niche_config: dict) -> List[RawSignal]:
        api = await self._get_x_api()
        signals: List[RawSignal] = []
        attempts = failures = 0
        last_error = ""

        # X's own trending topics
        for tab in X_TREND_TABS.get(niche, ["trending", "news"]):
            attempts += 1
            try:
                async for trend in api.trends(tab, limit=X_TRENDS_PER_TAB):
                    sig = self._trend_to_signal(trend, niche, tab)
                    if sig:
                        signals.append(sig)
            except Exception as e:
                failures += 1
                last_error = self._describe_x_error(e)
                logger.warning(f"[Twitter/twscrape] trends '{tab}' failed: {last_error}")

        # Recent, already-liked tweets for the niche's queries
        since = int(time.time() - 3600 * max(1, min(TWITTER_LOOKBACK_HOURS, 6)))
        queries = list(dict.fromkeys(
            niche_config.get("twitter_queries", [])[:4] + niche_config.get("seed_keywords", [])[:2]
        ))[:5]
        for term in queries:
            attempts += 1
            q = f'"{term}" lang:en -filter:retweets -filter:replies min_faves:10 since_time:{since}'
            try:
                async for tweet in api.search(q, limit=X_TWEETS_PER_QUERY, kv={"product": "Latest"}):
                    sig = self._x_tweet_to_signal(tweet, niche, term)
                    if sig:
                        signals.append(sig)
            except Exception as e:
                failures += 1
                last_error = self._describe_x_error(e)
                logger.warning(f"[Twitter/twscrape] search '{term}' failed: {last_error}")

        if attempts and failures == attempts:
            raise TwitterUnavailable(last_error or f"all {attempts} X requests failed")

        signals = self._dedupe(signals)
        logger.info(f"[Twitter/twscrape] {len(signals)} signals for niche={niche}")
        return signals

    @staticmethod
    def _dedupe(signals: List[RawSignal]) -> List[RawSignal]:
        """One signal per tweet/trend even when several queries return it."""
        seen, out = set(), []
        for s in signals:
            if s.source_id not in seen:
                seen.add(s.source_id)
                out.append(s)
        return out

    @staticmethod
    def _describe_x_error(e: Exception) -> str:
        text = f"{type(e).__name__}: {e}"
        if any(k in text for k in ("401", "403", "Unauthorized", "Forbidden", "NoAccount", "inactive")):
            return f"cookies rejected or account locked ({text[:140]}) — re-copy auth_token/ct0"
        return text[:200]

    def _trend_to_signal(self, trend, niche: str, tab: str) -> Optional[RawSignal]:
        try:
            name = (trend.name or "").strip()
            if not name:
                return None
            meta = getattr(trend, "trend_metadata", None)
            description = (getattr(meta, "meta_description", "") or "").strip()
            context = (getattr(meta, "domain_context", "") or "").strip()
            return RawSignal(
                platform="twitter_velocity",
                platform_trust=self.trust_weight,
                source_id=f"xtrend_{tab}_{name[:60]}",
                url="https://x.com/search?q=" + name.replace("#", "%23").replace(" ", "%20"),
                title=name,
                body=" · ".join(x for x in (context, description) if x),
                keywords=[name.lstrip("#")],
                score=parse_post_count(description),
                published_at=None,  # a trend has no publish time; it is "now" by definition
                niche=niche,
                raw_data={"type": "x_trend", "tab": tab, "rank": str(getattr(trend, "rank", "")),
                          "source": "twscrape"},
            )
        except Exception as e:
            logger.debug(f"[Twitter/twscrape] trend_to_signal error: {e}")
            return None

    def _x_tweet_to_signal(self, tweet, niche: str, query_term: str) -> Optional[RawSignal]:
        try:
            text = (tweet.rawContent or "").strip()
            date = tweet.date
            if not text or date is None or getattr(tweet, "retweetedTweet", None):
                return None
            likes, rts = tweet.likeCount or 0, tweet.retweetCount or 0
            if likes + rts < MIN_TWEET_ENGAGEMENT:
                return None
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            return RawSignal(
                platform="twitter_velocity",
                platform_trust=self.trust_weight,
                source_id=str(tweet.id),
                url=tweet.url or f"https://x.com/i/web/status/{tweet.id}",
                title=text[:280],
                hashtags=list(tweet.hashtags or []),
                keywords=[query_term],
                score=likes,
                comments=tweet.replyCount or 0,
                shares=rts + (tweet.quoteCount or 0),
                views=tweet.viewCount or 0,
                published_at=date.astimezone(timezone.utc).replace(tzinfo=None),
                niche=niche,
                raw_data={"query_term": query_term, "owner": getattr(tweet.user, "username", ""),
                          "source": "twscrape"},
            )
        except Exception as e:
            logger.debug(f"[Twitter/twscrape] tweet_to_signal error: {e}")
            return None

    # ── official API backend ──────────────────────────────────────────────────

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
