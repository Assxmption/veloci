"""
scrapers/instagram_scraper.py

Instagram Reels trend scraper for VELOCI — LIVE DATA ONLY.

This scraper returns real posts fetched from Instagram through Apify, or it
returns nothing. There is no cached corpus, no hashtag-page scrape and no seed
placeholder: if live data cannot be had, the scraper says so loudly in the log
and yields an empty list, so a fabricated "trend" can never enter the pipeline.

How a scrape works
  1. Pick a rotating batch of niche hashtags (so repeated runs cover the whole
     hashtag list instead of re-fetching the same top posts).
  2. Run the Apify actor once for that batch and poll until it finishes.
  3. Keep only items that are verifiably real and datable: a valid Instagram
     post URL, a parseable timestamp inside the freshness window, and a caption.
  4. Map them to RawSignal with provenance="live".

Free-tier economics (why there is a cache)
  Apify's free credits cover roughly 50 actor runs a month. Running every 30
  minutes for 3 niches would burn that in about 8 hours. So the raw items from a
  successful run are kept on disk and re-served — with their ORIGINAL post
  timestamps — until INSTAGRAM_REFRESH_HOURS has passed. Re-served items are
  tagged provenance="live_cached". Nothing here is ever generated.

Field mapping (Apify -> RawSignal)
  caption -> title (first line) + body | likesCount -> score
  videoViewCount / videoPlayCount -> views | commentsCount -> comments
  hashtags + caption tags -> hashtags | timestamp -> published_at (required)

Setup: add APIFY_TOKEN=apify_api_xxxxx to .env (console.apify.com -> Integrations).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Set, Tuple

import httpx
from loguru import logger

from config import (
    APIFY_MONTHLY_BUDGET_USD,
    APIFY_PRICE_PER_RESULT_USD,
    APIFY_TOKEN,
    INSTAGRAM_FAILURE_COOLDOWN_HOURS,
    INSTAGRAM_MAX_POST_AGE_HOURS,
    INSTAGRAM_MAX_TRUSTED_HASHTAGS,
    INSTAGRAM_MIN_POST_QUALITY,
    INSTAGRAM_REFRESH_HOURS,
    PLATFORM_TRUST,
)
from scrapers.base import BaseScraper, RawSignal
from scrapers.post_quality import (
    body_word_count,
    extract_hashtags,
    find_duplicate_posts,
    split_title_body,
    strip_markup,
    stuffing_quality,
)

# ─── APIFY ───────────────────────────────────────────────────────────────────
# NOTE: the Apify REST API uses "~" (not "/") between user and actor name.
HASHTAG_ACTOR = "apify~instagram-scraper"
APIFY_BASE = "https://api.apify.com/v2"

# Free plan: ~$5/month platform credits. The actor bills per RESULT, so the real
# limit is the dollar budget (config.APIFY_MONTHLY_BUDGET_USD); this run cap is a
# secondary safety net.
APIFY_MAX_RUNS_PER_MONTH = 100   # a refresh is now 2 runs (reels + posts); the $ budget is the real guard
APIFY_RESULTS_PER_RUN = 20       # Per hashtag, split evenly between reels and posts
APIFY_MAX_HASHTAGS_PER_RUN = 6
APIFY_POLL_INTERVAL_SECONDS = 10
APIFY_POLL_ATTEMPTS = 30         # 300s max wait, then the run is aborted
APIFY_RUN_TIMEOUT_SECONDS = 300  # Apify-side hard stop for a run
# A rejected-for-credit start (HTTP 402/403) won't fix itself within hours.
APIFY_NO_CREDIT_COOLDOWN_HOURS = 24

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APIFY_BUDGET_FILE = os.path.join(_ROOT, ".apify_budget.json")
CACHE_FILE = os.path.join(_ROOT, ".instagram_cache.json")
# Apify actor resultsType values. One run can only ask for one type, so a refresh
# is one run per type over the SAME hashtags with the SAME result count each —
# reels and posts get equal weight. Cached runs made any other way are discarded.
RESULT_TYPES = ("reels", "posts")
CACHE_RESULTS_KEY = "+".join(RESULT_TYPES)

# ─── QUERY HASHTAGS ──────────────────────────────────────────────────────────
# These are search TERMS handed to Apify, not data. Scraped content never comes
# from this list.
INSTAGRAM_HASHTAG_CORPUS: Dict[str, List[str]] = {
    "tech_ai": [
        "artificialintelligence", "chatgpt", "tech", "coding",
        "startup", "machinelearning", "ai", "programming",
        "openai", "gemini", "deeplearning", "techinnovation",
        "softwaredeveloper", "pythonprogramming", "aitools",
        "cloudcomputing", "saas", "automation", "robotics",
        "datascience", "neuralnetwork", "llm", "gpt",
        "techstartup", "appdevelopment",
    ],
    "finance": [
        "stockmarket", "investing", "crypto", "finance",
        "trading", "bitcoin", "personalfinance", "money",
        "nifty", "sensex", "mutualfunds", "wealthmanagement",
        "ethereum", "defi", "forextrading", "daytrading",
        "financialfreedom", "stocks", "investingtips",
        "cryptocurrency", "fintech", "budgeting",
        "stockmarketindia", "nifty50", "banknifty",
    ],
    "entertainment": [
        "viral", "comedy", "memes", "bollywood", "movies",
        "gaming", "music", "kpop", "anime", "funny",
        "dance", "challenges", "reelscomedy",
        "cinemaaddict", "moviereview", "binge", "webseries",
        "standup", "memesdaily", "funnyvideos",
        "entertainmentnews", "celebrity", "indianmemes",
        "marvelstudios", "netflixindia",
    ],
}

# Instagram-specific noise words to filter from hashtag analysis
INSTA_NOISE_TAGS = {
    "reels", "reel", "viral", "viralvideo", "trending", "trendingreels",
    "fyp", "foryou", "foryoupage", "explore", "explorepage", "follow",
    "followme", "like", "likeforlikes", "instagram", "instagood",
    "instadaily", "share", "comment", "subscribe", "new", "post",
    "content", "video", "reelsvideo", "reelsindia", "virul",
    "reelsinstagram", "repost",
}

# A real Instagram post URL: /p/, /reel/, /reels/ or /tv/ + shortcode.
_POST_URL_RE = re.compile(
    r"^https?://(?:www\.)?instagram\.com/(?:p|reel|reels|tv)/[A-Za-z0-9_-]{6,}/?(?:\?.*)?$"
)
_SHORTCODE_RE = re.compile(r"^[A-Za-z0-9_-]{6,}$")

# Fields the mapper reads. Everything else (e.g. commenter data) is not kept.
_KEEP_FIELDS = (
    "caption", "alt", "url", "shortCode", "id", "type",
    "likesCount", "commentsCount", "videoViewCount", "videoPlayCount",
    "viewCount", "igPlayCount", "sharesCount", "likes", "comments", "views", "hashtags",
    "timestamp", "takenAtTimestamp", "date", "createdAt",
    "ownerUsername", "ownerId", "audioUrl",
)


class InstagramScraper(BaseScraper):
    """Live-only Instagram Reels scraper (Apify). Returns [] when no live data."""

    def __init__(
        self,
        *,
        token: Optional[str] = None,
        budget_file: str = APIFY_BUDGET_FILE,
        cache_file: str = CACHE_FILE,
        refresh_hours: Optional[float] = None,
        max_post_age_hours: Optional[float] = None,
        poll_interval: float = APIFY_POLL_INTERVAL_SECONDS,
        monthly_budget_usd: Optional[float] = None,
        price_per_result_usd: Optional[float] = None,
        failure_cooldown_hours: Optional[float] = None,
    ):
        super().__init__(
            name="instagram_reels",
            trust_weight=PLATFORM_TRUST.get("instagram_reels", 0.73),
        )
        self._token = APIFY_TOKEN if token is None else token
        self._budget_file = budget_file
        self._cache_file = cache_file
        self._refresh_hours = (
            INSTAGRAM_REFRESH_HOURS if refresh_hours is None else refresh_hours
        )
        self._max_post_age_hours = (
            INSTAGRAM_MAX_POST_AGE_HOURS
            if max_post_age_hours is None else max_post_age_hours
        )
        self._poll_interval = poll_interval
        self._monthly_budget_usd = (
            APIFY_MONTHLY_BUDGET_USD if monthly_budget_usd is None else monthly_budget_usd
        )
        self._price_per_result = (
            APIFY_PRICE_PER_RESULT_USD if price_per_result_usd is None else price_per_result_usd
        )
        self._failure_cooldown_hours = (
            INSTAGRAM_FAILURE_COOLDOWN_HOURS
            if failure_cooldown_hours is None else failure_cooldown_hours
        )
        self._client: Optional[httpx.AsyncClient] = None
        self._budget = self._load_budget()
        self._fetch_error: Optional[str] = None   # why the last live fetch gave nothing
        self._last_run_usage: Optional[float] = None  # Apify's own cost for the last run
        self._last_run_message: str = ""

    # ─── SMALL HELPERS ────────────────────────────────────────────────────────

    def _has_token(self) -> bool:
        return bool(self._token and len(self._token) > 10)

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=90,
                headers={
                    "User-Agent": "VELOCI/2.0 TrendEngine",
                    "Accept": "application/json",
                    # Header, not ?token=: URLs end up in logs and error messages.
                    "Authorization": f"Bearer {self._token}",
                },
            )
        return self._client

    @staticmethod
    def _atomic_write_json(path: str, data: dict) -> None:
        """Write JSON via temp file + rename so a crash can't corrupt state."""
        directory = os.path.dirname(path) or "."
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, default=str)
            os.replace(tmp, path)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    # ─── BUDGET TRACKING ──────────────────────────────────────────────────────

    def _load_budget(self) -> dict:
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        try:
            with open(self._budget_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("month") == month:
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return self._fresh_budget(month)

    @staticmethod
    def _fresh_budget(month: str) -> dict:
        return {"month": month, "runs": 0, "last_run": None, "spent_usd": 0.0,
                "failures": 0, "cooldown_until": None}

    def _save_budget(self) -> None:
        try:
            self._atomic_write_json(self._budget_file, self._budget)
        except Exception as e:
            logger.warning(f"[Instagram] Could not save Apify budget file: {e}")

    def _run_cost_estimate(self, n_results: Optional[int] = None) -> float:
        n = n_results if n_results is not None else APIFY_MAX_HASHTAGS_PER_RUN * APIFY_RESULTS_PER_RUN
        return n * self._price_per_result

    def _budget_check(self) -> Tuple[bool, str]:
        """
        Return (can_run, reason). Resets the counters when the month rolls and
        refuses while cooling down after a failure or when the dollar budget
        (spend so far + the cost of one more full run) would be exceeded.
        """
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        if self._budget.get("month") != month:
            self._budget = self._fresh_budget(month)
        used = int(self._budget.get("runs", 0))
        if used >= APIFY_MAX_RUNS_PER_MONTH:
            return False, (
                f"Apify monthly budget exhausted ({used}/{APIFY_MAX_RUNS_PER_MONTH} runs)"
            )
        spent = float(self._budget.get("spent_usd", 0.0))
        nxt = self._run_cost_estimate()
        if spent + nxt > self._monthly_budget_usd:
            return False, (
                f"Apify spend budget reached (${spent:.2f} of ${self._monthly_budget_usd:.2f} "
                f"this month, next run ≈ ${nxt:.2f})"
            )
        until = self._budget.get("cooldown_until")
        if until:
            try:
                until_dt = datetime.fromisoformat(until)
                if datetime.now(timezone.utc) < until_dt:
                    hrs = (until_dt - datetime.now(timezone.utc)).total_seconds() / 3600
                    return False, f"cooling down {hrs:.1f}h after a failed Apify run"
            except ValueError:
                pass
        return True, f"{used} runs, ${spent:.2f} of ${self._monthly_budget_usd:.2f} used this month"

    def _record_apify_run(self, est_usd: float = 0.0) -> None:
        """Count a run as soon as it starts: Apify bills it even if it fails."""
        self._budget["runs"] = int(self._budget.get("runs", 0)) + 1
        self._budget["spent_usd"] = round(float(self._budget.get("spent_usd", 0.0)) + est_usd, 4)
        self._budget["last_run"] = datetime.now(timezone.utc).isoformat()
        self._budget["last_run_est_usd"] = est_usd
        self._save_budget()

    def _settle_run_cost(self, actual_usd: Optional[float]) -> None:
        """Replace the start-time estimate with Apify's own number when it gave one."""
        if actual_usd is None:
            return
        est = float(self._budget.get("last_run_est_usd", 0.0))
        self._budget["spent_usd"] = round(
            max(0.0, float(self._budget.get("spent_usd", 0.0)) - est + actual_usd), 4
        )
        self._budget["last_run_est_usd"] = actual_usd
        self._save_budget()

    def _record_failure(self, cooldown_hours: Optional[float] = None) -> None:
        hrs = self._failure_cooldown_hours if cooldown_hours is None else cooldown_hours
        self._budget["failures"] = int(self._budget.get("failures", 0)) + 1
        self._budget["cooldown_until"] = (
            datetime.now(timezone.utc) + timedelta(hours=hrs)
        ).isoformat()
        self._save_budget()

    def _record_success(self) -> None:
        if self._budget.get("failures") or self._budget.get("cooldown_until"):
            self._budget["failures"] = 0
            self._budget["cooldown_until"] = None
            self._save_budget()

    # ─── ON-DISK CACHE OF REAL APIFY ITEMS ────────────────────────────────────

    def _read_cache_file(self) -> dict:
        try:
            with open(self._cache_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _cache_entry(self, niche: str) -> dict:
        return self._read_cache_file().get("niches", {}).get(niche, {})

    def _fresh_cached_items(self, niche: str) -> Optional[Tuple[List[dict], float]]:
        """Return (items, age_hours) if a cached run is still within the refresh window."""
        entry = self._cache_entry(niche)
        if entry.get("results_type") != CACHE_RESULTS_KEY:
            return None  # cached by an older request (posts-only or reels-only)
        fetched = entry.get("fetched_at")
        items = entry.get("items")
        if not fetched or not isinstance(items, list) or not items:
            return None
        try:
            fetched_dt = datetime.fromisoformat(fetched)
        except ValueError:
            return None
        age_h = (datetime.now(timezone.utc) - fetched_dt).total_seconds() / 3600
        if age_h < 0 or age_h >= self._refresh_hours:
            return None
        return items, age_h

    def _write_cache(self, niche: str, items: List[dict], next_offset: int) -> None:
        data = self._read_cache_file()
        data.setdefault("niches", {})[niche] = {
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "items": items,
            "next_offset": next_offset,
            "results_type": CACHE_RESULTS_KEY,
        }
        try:
            self._atomic_write_json(self._cache_file, data)
        except Exception as e:
            logger.warning(f"[Instagram] Could not write cache: {e}")

    @staticmethod
    def _trim_item(item: dict) -> dict:
        """Keep only the fields we map; drops commenter data and large blobs."""
        slim = {k: item[k] for k in _KEEP_FIELDS if k in item}
        tagged = item.get("taggedUsers")
        if isinstance(tagged, list):
            slim["taggedUsers"] = [
                {
                    "username": tu.get("username", ""),
                    "full_name": tu.get("full_name", ""),
                    "is_verified": bool(tu.get("is_verified", False)),
                }
                for tu in tagged if isinstance(tu, dict) and tu.get("username")
            ]
        return slim

    # ─── HEALTH CHECK ─────────────────────────────────────────────────────────

    async def health_check(self) -> bool:
        """True only if live data can actually be fetched right now."""
        if not self._has_token():
            logger.error("[Instagram] APIFY_TOKEN not set — Instagram is DISABLED (no fallback data)")
            return False
        try:
            client = await self._get_client()
            r = await client.get(
                f"{APIFY_BASE}/acts/{HASHTAG_ACTOR}", params={"token": self._token}
            )
        except Exception as e:
            logger.error(f"[Instagram] Apify unreachable: {e}")
            return False
        if r.status_code != 200:
            logger.error(f"[Instagram] Apify returned HTTP {r.status_code} on health probe")
            return False
        ok, reason = self._budget_check()
        if not ok:
            logger.error(f"[Instagram] {reason} — no live Instagram data until next month")
            return False
        logger.info(f"[Instagram] Apify OK ({reason})")
        return True

    # ─── MAIN SCRAPE ──────────────────────────────────────────────────────────

    async def scrape(self, niche: str, niche_config: dict) -> List[RawSignal]:
        """Return live Instagram signals for the niche, or [] (never fabricated)."""
        if not self._has_token():
            logger.error(
                f"[Instagram] No APIFY_TOKEN — returning 0 signals for {niche} (no fallback data)"
            )
            self.last_error = "APIFY_TOKEN is not set"
            return []

        # 1. Re-serve a recent real run — but only while it still yields posts.
        cached = self._fresh_cached_items(niche)
        if cached:
            items, age_h = cached
            signals, stats = self._items_to_signals(items, niche, "live_cached", round(age_h, 1))
            if signals:
                logger.info(
                    f"[Instagram] {niche}: re-using live Apify run from {age_h:.1f}h ago "
                    f"(refresh every {self._refresh_hours}h)"
                )
                logger.info(
                    f"[Instagram] {niche}: {len(signals)} live signals from {len(items)} items "
                    f"(dropped: {stats})"
                )
                return signals
            # Everything in the cached batch has aged out or been filtered. Holding
            # on to it for the rest of the refresh window would leave Instagram
            # empty while budget remains, so drop it and fetch again.
            logger.warning(
                f"[Instagram] {niche}: cached run has no usable posts left "
                f"(dropped: {stats}) — fetching fresh data"
            )
            self._invalidate_cache(niche)

        # 2. Fresh run, if the budget / cooldown allow it.
        can_run, reason = self._budget_check()
        if not can_run:
            logger.error(f"[Instagram] {niche}: 0 signals — {reason}")
            self.last_error = reason
            return []
        items = await self._fetch_live(niche, niche_config)
        if not items:
            msg = self._fetch_error or "Apify run failed or returned no usable items"
            logger.error(f"[Instagram] {niche}: 0 signals — {msg}")
            self.last_error = msg
            return []

        signals, stats = self._items_to_signals(items, niche, "live", 0.0)
        logger.info(
            f"[Instagram] {niche}: {len(signals)} live signals from {len(items)} items "
            f"(dropped: {stats})"
        )
        if not signals:
            logger.warning(
                f"[Instagram] {niche}: every item was filtered out — "
                f"check INSTAGRAM_MAX_POST_AGE_HOURS={self._max_post_age_hours}"
            )
        return signals

    # ─── APIFY RUN ────────────────────────────────────────────────────────────

    def _invalidate_cache(self, niche: str) -> None:
        """Forget a niche's cached items but keep its hashtag rotation offset."""
        data = self._read_cache_file()
        entry = data.get("niches", {}).get(niche)
        if entry is None:
            return
        entry["items"] = []
        try:
            self._atomic_write_json(self._cache_file, data)
        except Exception as e:
            logger.warning(f"[Instagram] Could not update cache: {e}")

    def _pick_batch(self, niche: str, niche_config: dict) -> Tuple[List[str], int]:
        all_tags = self._get_niche_hashtags(niche, niche_config)
        if not all_tags:
            return [], 0
        offset = int(self._cache_entry(niche).get("next_offset", 0)) % len(all_tags)
        size = min(APIFY_MAX_HASHTAGS_PER_RUN, len(all_tags))
        batch = [all_tags[(offset + i) % len(all_tags)] for i in range(size)]
        return batch, (offset + size) % len(all_tags)

    @staticmethod
    def _payload(batch: List[str], results_limit: int, results_type: str) -> dict:
        return {
            "directUrls": [f"https://www.instagram.com/explore/tags/{t}/" for t in batch],
            # "reels" returns the hashtag's top video posts (views included);
            # "posts" returns the page's feed, which is mostly images/carousels.
            "resultsType": results_type,
            "resultsLimit": results_limit,
            "searchType": "hashtag",
            "searchLimit": results_limit,
        }

    async def _start_run(self, client: httpx.AsyncClient, batch: List[str], max_items: int,
                         results_limit: int, results_type: str):
        """POST the run. Returns (run_id, dataset_id) or sets self._fetch_error and returns None."""
        try:
            r = await client.post(
                f"{APIFY_BASE}/acts/{HASHTAG_ACTOR}/runs",
                # maxItems: Apify never charges for more than this many results.
                # timeout: Apify-side hard stop, so a stuck run can't bill forever.
                params={"maxItems": max_items, "timeout": APIFY_RUN_TIMEOUT_SECONDS},
                json=self._payload(batch, results_limit, results_type),
            )
        except Exception as e:
            self._fetch_error = f"could not reach Apify: {e}"
            return None

        if r.status_code in (200, 201):
            run = r.json().get("data", {})
            run_id, dataset_id = run.get("id"), run.get("defaultDatasetId")
            if run_id and dataset_id:
                return run_id, dataset_id
            self._fetch_error = "Apify response lacked run/dataset id"
            return None

        body = r.text[:200]
        if r.status_code == 401:
            self._fetch_error = "Apify rejected the token (HTTP 401) — check APIFY_TOKEN"
        elif r.status_code in (402, 403):
            self._fetch_error = (
                f"Apify refused the run (HTTP {r.status_code}): no credit left or usage "
                f"limit reached — {body}"
            )
            self._record_failure(APIFY_NO_CREDIT_COOLDOWN_HOURS)
        elif r.status_code == 404:
            self._fetch_error = f"Apify actor '{HASHTAG_ACTOR}' not found (HTTP 404): {body}"
        elif r.status_code == 429:
            self._fetch_error = "Apify rate limit (HTTP 429)"
            self._record_failure(1)
        else:
            self._fetch_error = f"Apify run failed to start (HTTP {r.status_code}): {body}"
        return None

    async def _fetch_live(self, niche: str, niche_config: dict) -> List[dict]:
        """Run the Apify actor for one rotating hashtag batch. [] on any failure."""
        self._fetch_error = None
        client = await self._get_client()
        batch, next_offset = self._pick_batch(niche, niche_config)
        if not batch:
            self._fetch_error = "no hashtags configured"
            return []

        # Equal count per result type, per hashtag.
        per_type = max(APIFY_RESULTS_PER_RUN // len(RESULT_TYPES), 1)
        max_items = len(batch) * per_type
        logger.info(
            f"[Instagram] {niche}: Apify runs for #{', #'.join(batch)} — "
            f"{per_type} {' + '.join(RESULT_TYPES)} per hashtag "
            f"(≤{max_items * len(RESULT_TYPES)} results ≈ "
            f"${self._run_cost_estimate(max_items * len(RESULT_TYPES)):.2f})"
        )

        items: List[dict] = []
        errors: List[str] = []
        runs_started = 0
        for results_type in RESULT_TYPES:
            self._fetch_error = None
            started = await self._start_run(client, batch, max_items, per_type, results_type)
            if not started:
                errors.append(f"{results_type}: {self._fetch_error}")
                logger.error(f"[Instagram] {niche}: {self._fetch_error}")
                break  # a rejected token / no credit / missing actor fails the other run too
            run_id, dataset_id = started
            runs_started += 1
            self._record_apify_run(self._run_cost_estimate(max_items))

            raw_items = await self._poll_apify_results(client, run_id, dataset_id)
            self._settle_run_cost(self._last_run_usage)
            got = [self._trim_item(i) for i in raw_items if isinstance(i, dict)]
            # A post can come back from both runs (e.g. a video in the posts feed):
            # keep the first copy so no post counts twice.
            seen = {self._post_url(i) or i.get("id") for i in items}
            got = [i for i in got if (self._post_url(i) or i.get("id")) not in seen]
            for it in got:
                it["_requested_as"] = results_type
            if got:
                items.extend(got)
            else:
                errors.append(
                    f"{results_type}: run {run_id} returned no items"
                    + (f" ({self._last_run_message})" if self._last_run_message else "")
                )
            if self._fetch_error:
                errors.append(f"{results_type}: {self._fetch_error}")

        if items:
            self._fetch_error = None
            for e in errors:
                logger.warning(f"[Instagram] {niche}: partial result — {e}")
            self._record_success()
            self._write_cache(niche, items, next_offset)
        else:
            self._fetch_error = "; ".join(errors) or "Apify returned no items"
            if runs_started:  # a rejected start already set its own cooldown
                self._record_failure()  # billed or not, don't re-run next cycle
        return items

    async def _poll_apify_results(
        self, client: httpx.AsyncClient, run_id: str, dataset_id: str
    ) -> List[dict]:
        """
        Wait for the run to end, then read its dataset. A run that is still going
        after the wait is aborted (so it stops billing) and whatever it had
        produced is used. Failed / timed-out runs are read too: they often have
        partial results. Records Apify's own cost and status message.
        """
        self._last_run_usage, self._last_run_message = None, ""
        status = ""
        for _ in range(APIFY_POLL_ATTEMPTS):
            await asyncio.sleep(self._poll_interval)
            try:
                status_r = await client.get(f"{APIFY_BASE}/actor-runs/{run_id}")
            except Exception as e:
                logger.debug(f"[Instagram] Poll error: {e}")
                continue
            if status_r.status_code != 200:
                continue
            data = status_r.json().get("data", {})
            status = data.get("status", "")
            if status in ("SUCCEEDED", "FAILED", "ABORTED", "TIMED-OUT"):
                usage = data.get("usageTotalUsd")
                self._last_run_usage = float(usage) if isinstance(usage, (int, float)) else None
                self._last_run_message = str(data.get("statusMessage") or "")[:200]
                break
        else:
            logger.warning(
                f"[Instagram] Apify run {run_id} still {status or 'unknown'} after "
                f"{APIFY_POLL_ATTEMPTS * self._poll_interval:.0f}s — aborting it, using what it produced"
            )
            try:
                await client.post(f"{APIFY_BASE}/actor-runs/{run_id}/abort")
            except Exception as e:
                logger.debug(f"[Instagram] Abort failed: {e}")
            status = "ABORTED"

        if status != "SUCCEEDED":
            logger.error(
                f"[Instagram] Apify run {run_id} ended as {status}"
                + (f": {self._last_run_message}" if self._last_run_message else "")
            )
            self._fetch_error = f"Apify run ended as {status}" + (
                f": {self._last_run_message}" if self._last_run_message else ""
            )

        try:
            items_r = await client.get(
                f"{APIFY_BASE}/datasets/{dataset_id}/items",
                params={"format": "json", "limit": 150},
            )
            if items_r.status_code == 200:
                items = items_r.json()
                return items if isinstance(items, list) else []
            logger.error(f"[Instagram] Dataset fetch HTTP {items_r.status_code}")
        except Exception as e:
            logger.error(f"[Instagram] Failed to fetch dataset: {e}")
        return []

    # ─── DIAGNOSTICS ──────────────────────────────────────────────────────────

    async def diagnose(self, niche: Optional[str] = None, niche_config: Optional[dict] = None) -> List[str]:
        """
        Human-readable self-check, for `python main.py --instagram-check [--niche N]`.
        Checks the token, shows Apify's own usage numbers and — only when a niche
        is given — does one TINY real run (1 hashtag, <=5 results, about a cent)
        and prints what Apify returned and how the mapper treated it.
        """
        out: List[str] = []
        if not self._has_token():
            return ["✗ APIFY_TOKEN is not set (put APIFY_TOKEN=apify_api_... in .env)"]
        out.append(f"✓ token present ({self._token[:10]}…)")
        client = await self._get_client()

        try:
            me = await client.get(f"{APIFY_BASE}/users/me")
            if me.status_code == 200:
                d = me.json().get("data", {})
                plan = d.get("plan") or {}
                out.append(f"✓ token accepted — user {d.get('username', '?')}, plan {plan.get('id') or plan or '?'}")
            elif me.status_code == 401:
                return out + ["✗ Apify rejected the token (HTTP 401) — regenerate it in Apify → Settings → Integrations"]
            else:
                out.append(f"? /users/me returned HTTP {me.status_code}: {me.text[:150]}")
        except Exception as e:
            return out + [f"✗ cannot reach api.apify.com: {e}"]

        try:
            lim = await client.get(f"{APIFY_BASE}/users/me/limits")
            if lim.status_code == 200:
                d = lim.json().get("data", {})
                used = (d.get("current") or {}).get("monthlyUsageUsd")
                cap = (d.get("limits") or {}).get("maxMonthlyUsageUsd")
                out.append(f"✓ Apify usage this month: ${used} of ${cap}" if used is not None
                           else f"? usage fields not found in limits response (keys: {list(d)[:8]})")
            else:
                out.append(f"? /users/me/limits returned HTTP {lim.status_code}")
        except Exception as e:
            out.append(f"? could not read usage: {e}")

        ok, reason = self._budget_check()
        out.append(f"{'✓' if ok else '✗'} local budget guard: {reason}")

        if not niche:
            out.append("· add --niche <name> to also do a tiny real run (≈5 results)")
            return out

        batch, _ = self._pick_batch(niche, niche_config or {})
        if not batch:
            return out + [f"✗ no hashtags for niche '{niche}'"]
        batch = batch[:1]
        out.append(f"→ tiny runs: #{batch[0]}, max 5 results each for: {', '.join(RESULT_TYPES)}")
        for results_type in RESULT_TYPES:
            self._fetch_error = None
            started = await self._start_run(client, batch, 5, 5, results_type)
            if not started:
                out.append(f"✗ {results_type} run did not start: {self._fetch_error}")
                return out
            run_id, dataset_id = started
            self._record_apify_run(self._run_cost_estimate(5))
            raw = await self._poll_apify_results(client, run_id, dataset_id)
            self._settle_run_cost(self._last_run_usage)
            out.append(
                f"{'✓' if raw else '✗'} {results_type}: run {run_id}: {len(raw)} items, "
                f"cost ${self._last_run_usage if self._last_run_usage is not None else '?'}"
                + (f", message: {self._last_run_message}" if self._last_run_message else "")
            )
            if self._fetch_error:
                out.append(f"  note: {self._fetch_error}")
            if raw:
                kinds: Dict[str, int] = {}
                for i in raw:
                    kinds[str(i.get("type"))] = kinds.get(str(i.get("type")), 0) + 1
                first = raw[0]
                out.append(f"  item types: {kinds}")
                out.append(f"  first: timestamp={first.get('timestamp')!r} type={first.get('type')!r} "
                           f"likes={first.get('likesCount')!r} "
                           f"views={first.get('videoViewCount') or first.get('videoPlayCount') or first.get('igPlayCount')!r} "
                           f"url={first.get('url')!r}")
                signals, stats = self._items_to_signals(
                    [self._trim_item(i) for i in raw if isinstance(i, dict)], niche, "live", 0.0)
                out.append(f"  mapper: {len(signals)} usable of {len(raw)} (dropped: {stats or 'none'})")
        return out

    # ─── MAPPING + VALIDATION ─────────────────────────────────────────────────

    @staticmethod
    def _parse_timestamp(item: dict) -> Optional[datetime]:
        """Return an aware-UTC datetime, or None if there is no valid timestamp."""
        now = datetime.now(timezone.utc)
        for field_name in ("timestamp", "takenAtTimestamp", "date", "createdAt"):
            ts = item.get(field_name)
            if not ts:
                continue
            try:
                if isinstance(ts, (int, float)):
                    if ts > 1e12:  # milliseconds
                        ts = ts / 1000.0
                    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
                else:
                    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
                    dt = (
                        dt.replace(tzinfo=timezone.utc)
                        if dt.tzinfo is None else dt.astimezone(timezone.utc)
                    )
            except (ValueError, TypeError, OSError, OverflowError):
                continue
            if dt > now + timedelta(hours=1):  # Clock-skewed / bogus future date
                continue
            return dt
        return None

    @staticmethod
    def _post_url(item: dict) -> Optional[str]:
        """Return a validated real Instagram post URL, or None."""
        url = (item.get("url") or "").strip()
        if url:
            return url if _POST_URL_RE.match(url) else None
        shortcode = (item.get("shortCode") or "").strip()
        if shortcode and _SHORTCODE_RE.match(shortcode):
            return f"https://www.instagram.com/p/{shortcode}/"
        return None

    def _items_to_signals(
        self,
        items: List[dict],
        niche: str,
        provenance: str,
        cache_age_hours: float,
    ) -> Tuple[List[RawSignal], Dict[str, int]]:
        """
        Validate, quality-score and map Apify items. Anything that can't be
        verified, is noise, or is a copy of another post is dropped and counted.
        """
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(hours=self._max_post_age_hours)
        stats = {
            "bad_url": 0, "bad_timestamp": 0, "stale": 0,
            "no_text": 0, "low_quality": 0, "duplicate": 0,
        }

        # Pass 1: per-post checks.
        candidates: List[dict] = []
        for item in items:
            url = self._post_url(item)
            if not url:
                stats["bad_url"] += 1
                continue
            published_at = self._parse_timestamp(item)
            if published_at is None:
                stats["bad_timestamp"] += 1
                continue
            if published_at < cutoff:
                stats["stale"] += 1
                continue
            prep = self._assess_text(item)
            if prep is None:
                stats["no_text"] += 1
                continue
            if prep["quality"] < INSTAGRAM_MIN_POST_QUALITY:
                stats["low_quality"] += 1
                continue
            prep.update(item=item, url=url, published_at=published_at)
            candidates.append(prep)

        # Pass 2: drop copy-pasted captions (keep the highest-engagement copy).
        dupes = find_duplicate_posts(
            [c["caption_body"] for c in candidates],
            # Quality-weighted, so on a tie the cleaner copy is the one kept.
            [c["engagement"] * c["quality"] for c in candidates],
        )
        stats["duplicate"] = len(dupes)

        signals = [
            self._build_signal(c, niche, provenance, cache_age_hours)
            for i, c in enumerate(candidates) if i not in dupes
        ]
        return signals, {k: v for k, v in stats.items() if v}

    @staticmethod
    def _assess_text(item: dict) -> Optional[dict]:
        """
        Score one post's caption. Returns None if it has no usable text at all.

        Hashtags are removed from the text that gets embedded (they are kept as
        metadata only when the post isn't stuffed), so a caption can't borrow a
        trending topic just by listing its hashtags.
        """
        caption = item.get("caption", "") or ""
        alt_text = (item.get("alt", "") or "").strip()

        all_tags = extract_hashtags(caption, item.get("hashtags"))
        caption_body = strip_markup(caption)
        words = body_word_count(caption)

        if words == 0 and not alt_text:
            return None  # empty, or hashtags only

        quality = stuffing_quality(len(all_tags), words, INSTAGRAM_MAX_TRUSTED_HASHTAGS)
        text_for_title = caption_body
        if words == 0:
            # Alt text only (no caption words): usable as text but weak evidence.
            text_for_title = alt_text
            quality *= 0.5

        stuffed = len(all_tags) > INSTAGRAM_MAX_TRUSTED_HASHTAGS
        trusted_tags: List[str] = []
        if not stuffed:
            trusted_tags = [
                t for t in sorted(all_tags)
                if len(t) >= 3 and t not in INSTA_NOISE_TAGS
            ]

        # Instagram reports hidden like counts as -1 -> treat as unknown (0).
        likes = max(int(item.get("likesCount", 0) or item.get("likes", 0) or 0), 0)
        comments = max(int(item.get("commentsCount", 0) or item.get("comments", 0) or 0), 0)
        views = int(
            item.get("videoViewCount", 0) or item.get("videoPlayCount", 0)
            or item.get("igPlayCount", 0)
            or item.get("viewCount", 0) or item.get("views", 0) or 0
        )
        return {
            "caption_body": caption_body,
            "text_for_title": text_for_title,
            "n_hashtags": len(all_tags),
            "stuffed": stuffed,
            "trusted_tags": trusted_tags,
            "quality": round(quality, 3),
            "likes": likes, "comments": comments, "views": views,
            "shares": max(int(item.get("sharesCount", 0) or 0), 0),
            "engagement": likes + comments * 5 + views * 0.01,
        }

    def _build_signal(
        self,
        c: dict,
        niche: str,
        provenance: str,
        cache_age_hours: float,
    ) -> RawSignal:
        """Build a RawSignal from an assessed candidate."""
        item = c["item"]

        # ── Tagged users (authority signal) ──────────────────────────────────
        tagged_users: List[dict] = []
        verified_tags: List[str] = []
        for tu in item.get("taggedUsers", []) or []:
            if isinstance(tu, dict) and tu.get("username"):
                verified = bool(tu.get("is_verified", False))
                tagged_users.append({
                    "username": tu["username"],
                    "full_name": tu.get("full_name", ""),
                    "verified": verified,
                })
                if verified:
                    verified_tags.append(tu["username"])

        title, body = split_title_body(c["text_for_title"], fallback=c["url"])
        keywords = list(c["trusted_tags"][:10])
        for vt in verified_tags[:3]:
            if vt not in keywords:
                keywords.append(vt)

        engagement_density = c["engagement"] + len(verified_tags) * 50
        audio_url = item.get("audioUrl", "") or ""

        return self._make_signal(
            source_id=c["url"].split("?")[0].rstrip("/").split("/")[-1],
            url=c["url"],
            title=title,
            body=body,
            hashtags=c["trusted_tags"][:20],
            keywords=keywords[:12],
            score=c["likes"],
            views=c["views"],
            shares=c["shares"],
            comments=c["comments"],
            published_at=c["published_at"],
            niche=niche,
            provenance=provenance,
            quality=c["quality"],
            raw_data={
                "source_type": "instagram_apify",
                "cache_age_hours": cache_age_hours,
                "content_type": item.get("type", "Unknown") or "Unknown",
                "likes": c["likes"],
                "views": c["views"],
                "comments": c["comments"],
                "n_hashtags": c["n_hashtags"],
                "hashtags_stuffed": c["stuffed"],
                "engagement_density": engagement_density,
                "owner": item.get("ownerUsername", "") or "",
                "owner_id": item.get("ownerId", "") or "",
                "tagged_users": tagged_users[:10],
                "verified_tags": verified_tags,
                "has_audio": bool(audio_url),
            },
        )

    # ─── HASHTAG SELECTION ────────────────────────────────────────────────────

    def _get_niche_hashtags(self, niche: str, niche_config: dict) -> List[str]:
        """Ordered, de-duplicated hashtag list: niche list, seed keywords, twitter queries."""
        tags: List[str] = list(INSTAGRAM_HASHTAG_CORPUS.get(niche, []))

        for kw in niche_config.get("seed_keywords", [])[:15]:
            tag = kw.lower().replace(" ", "").replace("-", "")
            if len(tag) >= 3 and tag not in INSTA_NOISE_TAGS:
                tags.append(tag)

        for q in niche_config.get("twitter_queries", [])[:5]:
            tag = q.lower().replace(" ", "").replace("#", "")
            if len(tag) >= 3 and tag not in INSTA_NOISE_TAGS:
                tags.append(tag)

        seen: Set[str] = set()
        unique: List[str] = []
        for tag in tags:
            if tag not in seen:
                seen.add(tag)
                unique.append(tag)
        return unique

    async def close(self) -> None:
        """Clean up HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
