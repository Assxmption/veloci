"""
scrapers/google_trends_scraper.py

Google search-interest signals. Three live sources, nothing synthetic:

  1. Trending searches RSS  (https://trends.google.com/trending/rss?geo=XX)
     What people are searching for right now, with Google's approximate traffic
     ("200K+"). Real, current, no key. Not niche-specific — the NLP stage's
     niche screening keeps what's relevant to the selected niche.
  2. Related RISING queries for the niche's seed keywords (pytrends, unofficial)
     Queries that grew fastest vs. baseline; "Breakout" is reported as 5000.
  3. Interest spikes: seed keywords whose latest reading is >=1.5x their 7-day
     average (pytrends).

Autocomplete suggestions used to be emitted here too, labelled "rising" with a
fixed score. They are static completions of the seed keywords, not a trend, so
they were removed.

Signals from (2) and (3) are search-interest readings with no publish time, so
published_at is None: they count as "seen now" for age filtering but never
contribute to velocity.

pytrends is unofficial and gets rate-limited (429); the RSS source works
without it. If every request of every source fails the scrape raises.
"""

from __future__ import annotations

import asyncio
import re
import time
from datetime import datetime, timezone
from typing import List, Optional

import feedparser
import httpx
from loguru import logger

from config import (
    GOOGLE_TRENDS_GEO, GOOGLE_TRENDS_TIMEFRAME, PLATFORM_TRUST,
)
from scrapers.base import BaseScraper, RawSignal

try:
    from pytrends.request import TrendReq
    HAS_PYTRENDS = True
except ImportError:  # pragma: no cover
    HAS_PYTRENDS = False

TRENDING_RSS_URL = "https://trends.google.com/trending/rss?geo={geo}"
TRENDING_GEOS = ["US", "IN", "GB"]

INTER_REQUEST_DELAY = 2.5  # seconds — be respectful, avoid 429
BREAKOUT_VALUE = 5000      # pytrends reports "Breakout" as a very large number


def parse_traffic(text: str) -> int:
    """'200K+' -> 200000, '1M+' -> 1000000, '500+' -> 500, junk -> 0."""
    m = re.match(r"\s*([\d.,]+)\s*([KMB]?)", (text or "").upper())
    if not m:
        return 0
    try:
        number = float(m.group(1).replace(",", ""))
    except ValueError:
        return 0
    return int(number * {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}[m.group(2)])


class GoogleTrendsScraper(BaseScraper):
    def __init__(self):
        super().__init__(
            name="google_trends_rising",
            trust_weight=PLATFORM_TRUST["google_trends_rising"],
        )

    def _get_client(self) -> "TrendReq":
        """
        pytrends client WITHOUT retries/backoff_factor: those params break on
        urllib3 2.x (method_whitelist -> allowed_methods). We retry ourselves.
        """
        return TrendReq(hl="en-US", tz=0, timeout=(10, 30))

    async def health_check(self) -> bool:
        """True if the trending-searches RSS answers (pytrends not required)."""
        loop = asyncio.get_event_loop()
        try:
            def _probe() -> bool:
                r = httpx.get(TRENDING_RSS_URL.format(geo="US"), timeout=10, follow_redirects=True)
                return r.status_code == 200 and bool(feedparser.parse(r.text).entries)
            return await loop.run_in_executor(None, _probe)
        except Exception as e:
            logger.error(f"[GoogleTrends] health_check failed: {e}")
            return False

    async def scrape(self, niche: str, niche_config: dict) -> List[RawSignal]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._scrape_sync, niche, niche_config)

    # ── 1. trending searches RSS ──────────────────────────────────────────────

    def parse_trending_rss(self, xml_text: str, niche: str, geo: str) -> List[RawSignal]:
        signals: List[RawSignal] = []
        for entry in feedparser.parse(xml_text).entries:
            title = (getattr(entry, "title", "") or "").strip()
            if not title:
                continue
            traffic_text = getattr(entry, "ht_approx_traffic", "") or ""
            traffic = parse_traffic(traffic_text)
            news_title = (getattr(entry, "ht_news_item_title", "") or "").strip()
            news_url = getattr(entry, "ht_news_item_url", "") or ""

            published_at: Optional[datetime] = None
            if getattr(entry, "published_parsed", None):
                published_at = datetime(*entry.published_parsed[:6])  # feedparser: UTC
            if published_at is None:
                continue  # no real timestamp -> skip rather than invent one

            signals.append(RawSignal(
                platform="google_trends_rising",
                platform_trust=self.trust_weight,
                source_id=f"gtrending_{geo}_{title[:40]}",
                url=news_url or f"https://trends.google.com/trends/explore?q={title.replace(' ', '+')}&geo={geo}",
                title=title,
                body=news_title,
                keywords=[title],
                score=min(traffic, 1_000_000),
                published_at=published_at,
                niche=niche,
                raw_data={"geo": geo, "approx_traffic": traffic_text, "type": "trending_search"},
            ))
        return signals

    def _scrape_trending_rss(self, niche: str) -> tuple:
        """Returns (signals, requests_ok, requests_failed)."""
        signals: List[RawSignal] = []
        ok = failed = 0
        for geo in TRENDING_GEOS:
            try:
                r = httpx.get(
                    TRENDING_RSS_URL.format(geo=geo), timeout=15, follow_redirects=True,
                    headers={"User-Agent": "Mozilla/5.0 (compatible; veloci-bot/1.0)"},
                )
                if r.status_code != 200:
                    failed += 1
                    logger.warning(f"[GoogleTrends] trending RSS geo={geo} returned {r.status_code}")
                    continue
                ok += 1
                signals.extend(self.parse_trending_rss(r.text, niche, geo))
            except Exception as e:
                failed += 1
                logger.warning(f"[GoogleTrends] trending RSS geo={geo} failed: {e}")
        return signals, ok, failed

    # ── 2 + 3. pytrends: rising queries and interest spikes ───────────────────

    def _scrape_pytrends(self, niche: str, seed_keywords: List[str]) -> tuple:
        signals: List[RawSignal] = []
        ok = failed = 0
        if not HAS_PYTRENDS or not seed_keywords:
            return signals, ok, failed
        pt = self._get_client()

        # Related RISING queries, batches of 5 seed keywords
        for i in range(0, len(seed_keywords[:10]), 5):
            batch = seed_keywords[i:i + 5]
            try:
                pt.build_payload(kw_list=batch, timeframe=GOOGLE_TRENDS_TIMEFRAME, geo=GOOGLE_TRENDS_GEO)
                time.sleep(INTER_REQUEST_DELAY)
                related = pt.related_queries()
                ok += 1
                for kw, data in related.items():
                    rising_df = data.get("rising") if isinstance(data, dict) else None
                    if rising_df is None or rising_df.empty:
                        continue
                    for _, row in rising_df.iterrows():
                        query = str(row.get("query", "")).strip()
                        value = int(row.get("value", 0))
                        if not query:
                            continue
                        signals.append(RawSignal(
                            platform="google_trends_rising",
                            platform_trust=self.trust_weight,
                            source_id=f"grelated_{kw[:10]}_{query[:25]}",
                            url=f"https://trends.google.com/trends/explore?q={query.replace(' ', '+')}",
                            title=query,
                            body=f"Rising related query for '{kw}' — growth: {value}%",
                            keywords=[kw, query],
                            score=min(value, 9999),
                            niche=niche,
                            published_at=None,
                            raw_data={"seed_keyword": kw, "value": value,
                                      "is_breakout": value >= BREAKOUT_VALUE, "type": "related_rising"},
                        ))
                time.sleep(INTER_REQUEST_DELAY)
            except Exception as e:
                failed += 1
                logger.warning(f"[GoogleTrends] related_rising failed batch={batch}: {e}")

        # Interest spikes
        try:
            top_seeds = seed_keywords[:3]
            pt.build_payload(kw_list=top_seeds, timeframe="now 7-d", geo="US")
            time.sleep(INTER_REQUEST_DELAY)
            iot = pt.interest_over_time()
            ok += 1
            if not iot.empty:
                for kw in top_seeds:
                    if kw not in iot.columns or len(iot[kw]) < 2:
                        continue
                    series = iot[kw]
                    avg = series[:-1].mean()
                    last = series.iloc[-1]
                    if avg > 0 and (last / avg) >= 1.5:
                        signals.append(RawSignal(
                            platform="google_trends_rising",
                            platform_trust=self.trust_weight,
                            source_id=f"gspike_{kw[:20]}",
                            url=f"https://trends.google.com/trends/explore?q={kw.replace(' ', '+')}",
                            title=f"Search spike: {kw}",
                            body=f"Interest {last:.0f} vs 7-day average {avg:.0f} ({last / avg:.2f}x)",
                            keywords=[kw],
                            score=int(last),
                            niche=niche,
                            published_at=None,
                            raw_data={"keyword": kw, "last_value": float(last), "avg_value": float(avg),
                                      "spike_ratio": float(last / avg), "type": "interest_spike"},
                        ))
        except Exception as e:
            failed += 1
            logger.warning(f"[GoogleTrends] interest_over_time failed: {e}")

        return signals, ok, failed

    def _scrape_sync(self, niche: str, niche_config: dict) -> List[RawSignal]:
        seed_keywords = niche_config.get("seed_keywords", [])

        rss_signals, rss_ok, rss_failed = self._scrape_trending_rss(niche)
        pt_signals, pt_ok, pt_failed = self._scrape_pytrends(niche, seed_keywords)

        if (rss_ok + pt_ok) == 0 and (rss_failed + pt_failed) > 0:
            raise RuntimeError(
                f"Google Trends: all {rss_failed + pt_failed} requests failed "
                "(network blocked or rate limited)"
            )

        signals = rss_signals + pt_signals
        logger.info(
            f"[GoogleTrends] {len(signals)} signals for niche={niche} "
            f"({len(rss_signals)} trending-searches, {len(pt_signals)} pytrends)"
        )
        return signals
