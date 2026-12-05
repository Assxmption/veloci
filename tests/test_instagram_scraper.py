"""
Offline tests for the live-only Instagram scraper.

Apify is simulated with httpx.MockTransport, so no network or token is needed.
Run:  python -m unittest discover -s tests -v
"""

import asyncio
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scrapers import instagram_scraper as ig  # noqa: E402

NICHE = "tech_ai"
NICHE_CFG = {"seed_keywords": ["AI", "tech"], "twitter_queries": ["ChatGPT"]}
TOKEN = "apify_api_" + "x" * 20


def iso(hours_ago: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).isoformat()


def good_item(code="DK5d7dWpM2t", hours_ago=5, **extra):
    item = {
        "url": f"https://www.instagram.com/reel/{code}/",
        "caption": f"OpenAI just shipped a new model {code}\nDetails inside #openai #ai",
        "likesCount": 1200, "commentsCount": 40, "videoViewCount": 90000,
        "timestamp": iso(hours_ago), "ownerUsername": "someone",
        "type": "Video", "hashtags": ["openai"],
    }
    item.update(extra)
    return item


class FakeApify:
    """Records calls and plays the Apify run/poll/dataset protocol."""

    def __init__(self, items, start_status=201):
        self.items = items
        self.start_status = start_status
        self.starts = []  # payloads of POSTed runs

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path.endswith("/runs"):
            self.starts.append(json.loads(request.content))
            if self.start_status not in (200, 201):
                return httpx.Response(self.start_status, text="boom")
            return httpx.Response(201, json={"data": {"id": "run1", "defaultDatasetId": "ds1"}})
        if "/actor-runs/" in path:
            return httpx.Response(200, json={"data": {"status": "SUCCEEDED"}})
        if "/datasets/" in path:
            return httpx.Response(200, json=self.items)
        if "/acts/" in path:
            return httpx.Response(200, json={"data": {}})
        return httpx.Response(404)


class InstagramScraperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def make(self, items=None, token=TOKEN, start_status=201, **kw):
        fake = FakeApify(items or [], start_status)
        scraper = ig.InstagramScraper(
            token=token,
            budget_file=os.path.join(self.tmp.name, "budget.json"),
            cache_file=os.path.join(self.tmp.name, "cache.json"),
            refresh_hours=kw.pop("refresh_hours", 48),
            max_post_age_hours=kw.pop("max_post_age_hours", 72),
            poll_interval=0,
        )
        scraper._client = httpx.AsyncClient(transport=httpx.MockTransport(fake.handler))
        return scraper, fake

    def run_scrape(self, scraper):
        return asyncio.run(scraper.scrape(NICHE, NICHE_CFG))

    # ── no data is ever invented ─────────────────────────────────────────────

    def test_no_token_returns_nothing_and_makes_no_calls(self):
        scraper, fake = self.make([good_item()], token="")
        self.assertEqual(self.run_scrape(scraper), [])
        self.assertEqual(fake.starts, [])
        self.assertFalse(asyncio.run(scraper.health_check()))

    def test_every_reason_for_returning_nothing_is_recorded_as_an_error(self):
        # No token / budget gone / Apify failed must read as "failed", not "ok, nothing found".
        scraper, _ = self.make([good_item()], token="")
        asyncio.run(scraper.safe_scrape(NICHE, NICHE_CFG))
        self.assertIn("APIFY_TOKEN", scraper.last_error)

        scraper, _ = self.make([good_item()])
        scraper._budget["runs"] = ig.APIFY_MAX_RUNS_PER_MONTH
        asyncio.run(scraper.safe_scrape(NICHE, NICHE_CFG))
        self.assertTrue(scraper.last_error)

        scraper, _ = self.make([good_item()], start_status=500)
        asyncio.run(scraper.safe_scrape(NICHE, NICHE_CFG))
        self.assertTrue(scraper.last_error)

        scraper, _ = self.make([good_item()])  # healthy run: no error
        self.assertTrue(asyncio.run(scraper.safe_scrape(NICHE, NICHE_CFG)))
        self.assertIsNone(scraper.last_error)

    def test_apify_start_failure_returns_nothing(self):
        scraper, _ = self.make([good_item()], start_status=500)
        self.assertEqual(self.run_scrape(scraper), [])

    def test_budget_exhausted_returns_nothing(self):
        scraper, fake = self.make([good_item()])
        scraper._budget["runs"] = ig.APIFY_MAX_RUNS_PER_MONTH
        self.assertEqual(self.run_scrape(scraper), [])
        self.assertEqual(fake.starts, [])

    def test_empty_dataset_returns_nothing(self):
        scraper, _ = self.make([])
        self.assertEqual(self.run_scrape(scraper), [])

    # ── validation of what Apify returns ─────────────────────────────────────

    def test_live_items_are_mapped_with_real_timestamps(self):
        scraper, fake = self.make([good_item(hours_ago=5)])
        signals = self.run_scrape(scraper)
        self.assertEqual(len(signals), 1)
        s = signals[0]
        self.assertEqual(s.provenance, "live")
        self.assertEqual(s.platform, "instagram_reels")
        self.assertEqual(s.views, 90000)
        self.assertEqual(s.title, "OpenAI just shipped a new model DK5d7dWpM2t")
        self.assertIsNotNone(s.published_at)
        self.assertIsNotNone(s.published_at.tzinfo)
        age_h = (datetime.now(timezone.utc) - s.published_at).total_seconds() / 3600
        self.assertAlmostEqual(age_h, 5, delta=0.1)
        self.assertEqual(len(fake.starts), 1)

    def test_unverifiable_items_are_dropped(self):
        items = [
            good_item("DK5d7dWpM2t"),                                    # kept
            good_item("DVtbdSeAcC7", timestamp=None),                    # no timestamp
            good_item("AbCdEfGhIj1", hours_ago=200),                     # stale
            good_item(url="https://www.instagram.com/reel/ai_replace_you/x/y"),  # bad URL
            good_item("ZzZzZzZzZz9", caption="", alt=""),                # no text
            good_item("QqQqQqQqQq8", timestamp=iso(-48)),                # future date
        ]
        items[3]["url"] = "https://example.com/not-instagram"
        signals = self.run_scrape(self.make(items)[0])
        self.assertEqual([s.source_id for s in signals], ["DK5d7dWpM2t"])

    def test_carousel_children_are_not_emitted(self):
        item = good_item(childPosts=[{"url": "https://www.instagram.com/p/ChildCode123/",
                                      "likesCount": 5, "caption": "dup"}])
        signals = self.run_scrape(self.make([item])[0])
        self.assertEqual(len(signals), 1)

    def test_epoch_timestamps_in_seconds_and_millis(self):
        now = datetime.now(timezone.utc).timestamp()
        items = [
            good_item("SecondsCode1", timestamp=now - 3600),
            good_item("MillisCode12", timestamp=(now - 3600) * 1000),
        ]
        signals = self.run_scrape(self.make(items)[0])
        self.assertEqual(len(signals), 2)

    # ── caption / hashtag noise ──────────────────────────────────────────────

    def test_hashtags_are_kept_out_of_title_and_body(self):
        s = self.run_scrape(self.make([good_item()])[0])[0]
        self.assertNotIn("#", s.title + s.body)
        self.assertIn("openai", s.hashtags)  # still available as metadata
        self.assertEqual(s.quality, 1.0)

    def test_hashtag_only_caption_is_dropped(self):
        item = good_item(caption="#ai #openai #gpt5 #chatgpt #tech", hashtags=[])
        self.assertEqual(self.run_scrape(self.make([item])[0]), [])

    def test_heavily_stuffed_post_is_dropped(self):
        tags = " ".join(f"#topic{chr(97 + i)}{chr(97 + i)}" for i in range(25))
        item = good_item(caption=f"watch this {tags}", hashtags=[])
        self.assertEqual(self.run_scrape(self.make([item])[0]), [])

    def test_moderately_stuffed_post_is_kept_but_downweighted_and_tags_ignored(self):
        tags = " ".join(f"#tag{chr(97 + i)}{chr(97 + i)}" for i in range(12))
        body = "this new model changes how teams ship software every single week now"
        item = good_item(caption=f"{body} {tags}", hashtags=[])
        s = self.run_scrape(self.make([item])[0])[0]
        self.assertLess(s.quality, 1.0)
        self.assertGreater(s.quality, ig.INSTAGRAM_MIN_POST_QUALITY)
        self.assertEqual(s.hashtags, [], "a stuffed post's hashtags must not be trusted")
        self.assertTrue(s.raw_data["hashtags_stuffed"])

    def test_quality_scales_engagement(self):
        tags = " ".join(f"#tag{chr(97 + i)}{chr(97 + i)}" for i in range(12))
        stuffed = good_item("StuffedCode1", caption=f"this new model changes how teams ship software every week {tags}", hashtags=[])
        clean = good_item("CleanCode123", caption="a different caption about shipping software with the new model")
        scraper = self.make([stuffed, clean])[0]
        by_code = {s.source_id: s for s in self.run_scrape(scraper)}
        self.assertLess(by_code["StuffedCode1"].engagement_score,
                        by_code["CleanCode123"].engagement_score)

    def test_copied_captions_keep_only_the_highest_engagement_copy(self):
        caption = "Breaking: huge announcement that everyone is talking about today"
        items = [
            good_item("CopyOne1111", caption=caption, likesCount=100, ownerUsername="a"),
            good_item("CopyTwo2222", caption=caption + " #fyp", likesCount=9000, ownerUsername="b"),
            good_item("CopyThree33", caption=caption.upper(), likesCount=50, ownerUsername="c"),
        ]
        signals = self.run_scrape(self.make(items)[0])
        self.assertEqual([s.source_id for s in signals], ["CopyTwo2222"])

    def test_on_a_tie_the_cleaner_copy_of_a_duplicate_is_kept(self):
        tags = " ".join(f"#tag{chr(97 + i)}{chr(97 + i)}" for i in range(12))
        words = "this new model changes how teams ship software every week"
        items = [good_item("StuffedCode1", caption=f"{words} {tags}", hashtags=[]),
                 good_item("CleanCode123", caption=words)]
        signals = self.run_scrape(self.make(items)[0])
        self.assertEqual([s.source_id for s in signals], ["CleanCode123"])

    def test_short_captions_are_not_treated_as_duplicates(self):
        items = [good_item("ShortOne111", caption="Wow", ownerUsername="a"),
                 good_item("ShortTwo222", caption="Wow", ownerUsername="b")]
        self.assertEqual(len(self.run_scrape(self.make(items)[0])), 2)

    # ── cache + budget ───────────────────────────────────────────────────────

    def test_cache_reuses_real_run_without_new_apify_call(self):
        scraper, fake = self.make([good_item()])
        first = self.run_scrape(scraper)
        second = self.run_scrape(scraper)
        self.assertEqual(len(fake.starts), 1, "second scrape must not start a new run")
        self.assertEqual(first[0].provenance, "live")
        self.assertEqual(second[0].provenance, "live_cached")
        self.assertEqual(first[0].published_at, second[0].published_at)

    def test_cache_expires_and_hashtags_rotate(self):
        scraper, fake = self.make([good_item()], refresh_hours=0)
        self.run_scrape(scraper)
        self.run_scrape(scraper)
        self.assertEqual(len(fake.starts), 2)
        first_urls, second_urls = fake.starts[0]["directUrls"], fake.starts[1]["directUrls"]
        self.assertEqual(len(first_urls), ig.APIFY_MAX_HASHTAGS_PER_RUN)
        self.assertTrue(set(first_urls).isdisjoint(second_urls), "batches should rotate")

    def test_run_is_counted_against_budget_and_persisted(self):
        scraper, _ = self.make([good_item()])
        self.run_scrape(scraper)
        with open(scraper._budget_file) as f:
            self.assertEqual(json.load(f)["runs"], 1)

    def test_cache_does_not_store_commenter_data(self):
        item = good_item(latestComments=[{"ownerUsername": "private_person", "text": "hi"}])
        scraper, _ = self.make([item])
        self.run_scrape(scraper)
        with open(scraper._cache_file) as f:
            self.assertNotIn("private_person", f.read())


if __name__ == "__main__":
    unittest.main()
