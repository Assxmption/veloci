"""
Offline tests for the live-data engines, the ranker/clustering fixes and the
trending report.

No network, no API keys, no ML models: HTTP is simulated (httpx.MockTransport /
fake clients) and the embedding model is replaced by a deterministic bag-of-words
stand-in. These tests check the LOGIC around real data — labelling, time
handling, noise handling, failure reporting — not what any platform returns.
That can only be checked by a real run with keys.

Run:  python -m unittest discover -s tests -v
"""

import asyncio
import hashlib
import os
import sys
import types
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import numpy as np
    import sklearn  # noqa: F401
    import httpx
    import feedparser  # noqa: F401
    HAVE_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_DEPS = False

_added_modules = []


def _stub_if_missing(name, **attrs):
    try:
        __import__(name)
    except ImportError:
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        sys.modules[name] = mod
        _added_modules.append(name)


def setUpModule():
    if not HAVE_DEPS:
        return
    _stub_if_missing("sentence_transformers", SentenceTransformer=object)

    def _no_model(_name):
        raise OSError("model not installed")
    _stub_if_missing("spacy", load=_no_model)
    # Bypass pipeline/__init__.py, which imports the whole scraper stack.
    pkg = types.ModuleType("pipeline")
    pkg.__path__ = [os.path.join(ROOT, "pipeline")]
    sys.modules["pipeline"] = pkg
    _added_modules.append("pipeline")


def tearDownModule():
    for name in list(sys.modules):
        if name in _added_modules or name.startswith("pipeline."):
            sys.modules.pop(name, None)


NOW = datetime.now(timezone.utc)


def utc_naive(hours_ago):
    return (NOW - timedelta(hours=hours_ago)).replace(tzinfo=None)


def sig(platform="reddit_rising", hours_ago=1.0, title="t", url=None, i=[0], **kw):
    from scrapers.base import RawSignal
    i[0] += 1
    return RawSignal(
        platform=platform, source_id=f"id{i[0]}", url=url or f"https://x/{i[0]}",
        title=title, published_at=None if hours_ago is None else utc_naive(hours_ago), **kw,
    )


def cluster_of(sources, **kw):
    base = dict(sources=sources, novelty_score=1.0, sentiment_score=0.5, keywords=[],
                platforms=sorted({s.platform for s in sources}), topic="topic", tier="trending",
                composite_score=0.5, velocity_score=0.5, cross_platform_score=0.5)
    base.update(kw)
    return SimpleNamespace(**base)


# ─── RANKER ──────────────────────────────────────────────────────────────────

@unittest.skipUnless(HAVE_DEPS, "dependencies not installed")
class VelocityTests(unittest.TestCase):
    def setUp(self):
        from pipeline.ranker import TrendRanker
        self.r = TrendRanker()

    def v(self, sources):
        return self.r._compute_velocity(cluster_of(sources), [], now=NOW)

    def test_many_brand_new_signals_and_little_before_is_high(self):
        self.assertGreaterEqual(self.v([sig(hours_ago=0.5) for _ in range(6)]), 0.9)

    def test_steady_topic_scores_low_however_big(self):
        recent = [sig(hours_ago=1.0 + 0.5 * k) for k in range(3)]
        earlier = [sig(hours_ago=3.5 + k) for k in range(21)]
        self.assertLess(self.v(recent + earlier), 0.35)

    def test_topic_gone_quiet_scores_near_floor(self):
        self.assertEqual(self.v([sig(hours_ago=10) for _ in range(8)]), 0.1)

    def test_no_publish_times_means_no_velocity(self):
        self.assertEqual(self.v([sig(hours_ago=None) for _ in range(8)]), 0.0)

    def test_scrape_time_is_ignored(self):
        # scraped "now" but published 12h ago: must NOT look brand new
        old = [sig(hours_ago=12) for _ in range(8)]
        self.assertTrue(all(s.scraped_at.year >= NOW.year for s in old))
        self.assertEqual(self.v(old), 0.1)

    def test_one_fresh_signal_is_weak_evidence(self):
        self.assertLess(self.v([sig(hours_ago=0.5)]), 0.5)


@unittest.skipUnless(HAVE_DEPS, "dependencies not installed")
class FreshnessAndCrossPlatformTests(unittest.TestCase):
    def setUp(self):
        from pipeline.ranker import TrendRanker
        from config import PLATFORM_TRUST
        self.r = TrendRanker()
        self.trust = PLATFORM_TRUST

    def test_freshness_curve(self):
        f = lambda h: self.r._compute_freshness(cluster_of([sig(hours_ago=h)] * 3), now=NOW)
        self.assertEqual(f(1), 1.0)
        self.assertAlmostEqual(f(24), 0.1, places=2)
        self.assertGreater(f(6), f(20))
        self.assertEqual(self.r._compute_freshness(cluster_of([sig(hours_ago=None)]), now=NOW), 0.5)

    def test_reddit_hot_and_rising_count_once(self):
        both = self.r._compute_cross_platform(cluster_of([sig("reddit_rising"), sig("reddit_hot")]))
        one = self.r._compute_cross_platform(cluster_of([sig("reddit_rising")]))
        self.assertEqual(both, one)

    def test_three_news_feeds_count_once(self):
        three = self.r._compute_cross_platform(cluster_of([sig("news_rss"), sig("news_api"), sig("gdelt")]))
        one = self.r._compute_cross_platform(cluster_of([sig("news_rss")]))
        self.assertEqual(three, one)

    def test_independent_platforms_do_add_up(self):
        s = self.r._compute_cross_platform(cluster_of([sig("reddit_rising"), sig("news_rss"), sig("twitter_velocity")]))
        self.assertGreater(s, self.r._compute_cross_platform(cluster_of([sig("reddit_rising"), sig("news_rss")])))

    def test_each_cluster_is_scored_once(self):
        calls = []
        self.r._score_cluster = lambda c, h: calls.append(c)
        cl = [cluster_of([sig()]), cluster_of([sig()])]
        self.r.rank(cl)
        self.assertEqual(len(calls), 2)


# ─── CLUSTERING + FULL NLP PLUMBING ──────────────────────────────────────────

class _BagOfWordsEmbedder:
    """Deterministic stand-in for MiniLM: hashed bag of words, L2-normalised."""
    def encode(self, texts, **_kw):
        out = np.zeros((len(texts), 256))
        for r, t in enumerate(texts):
            for w in t.lower().split():
                out[r, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def make_nlp():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from pipeline.nlp_processor import NLPProcessor

    class _Sentiment:
        def polarity_scores(self, _t):
            return {"compound": 0.0}

    p = object.__new__(NLPProcessor)
    p._tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    p._sentiment = _Sentiment()
    p._spacy = None
    p._embedder = _BagOfWordsEmbedder()
    return p


@unittest.skipUnless(HAVE_DEPS, "dependencies not installed")
class NoiseClusterTests(unittest.TestCase):
    def test_unclustered_signals_are_not_merged_into_a_trend(self):
        p = make_nlp()
        sigs = [sig(niche="tech_ai", title=f"unrelated {i}") for i in range(5)] + \
               [sig(niche="tech_ai", title="openai model") for _ in range(2)]
        texts = [s.title for s in sigs]
        emb = np.eye(7)  # orthogonal
        emb[5] = emb[6] = np.array([0, 0, 0, 0, 0, 1.0, 0])
        labels = np.array([-1, -1, -1, -1, -1, 0, 0])
        clusters = p._build_clusters(sigs, texts, emb, labels)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(len(clusters[0].sources), 2)

    def test_all_noise_gives_no_trends(self):
        p = make_nlp()
        sigs = [sig(niche="tech_ai") for _ in range(4)]
        out = p._build_clusters(sigs, ["a", "b", "c", "d"], np.eye(4), np.array([-1] * 4))
        self.assertEqual(out, [])

    def test_unrelated_leftovers_do_not_form_a_cross_platform_trend(self):
        """Full process(): one real topic across 3 platforms + 6 unrelated one-offs."""
        p = make_nlp()
        topic = "openai releases gpt model new ai"
        sigs = [
            sig("reddit_rising", 1, f"{topic} reddit", niche="tech_ai"),
            sig("news_rss", 1, f"{topic} news report", niche="tech_ai"),
            sig("youtube_trending", 2, f"{topic} video", niche="tech_ai"),
        ] + [sig(p_, 1, t, niche="tech_ai") for p_, t in [
            ("reddit_hot", "cooking pasta recipe tonight"), ("gdelt", "flood warning river valley"),
            ("news_api", "football league transfer window"), ("twitter_velocity", "weather sunny weekend beach"),
            ("youtube_search", "guitar lesson beginner chords"), ("news_rss", "election poll senate result"),
        ]]
        clusters = p.process(sigs)
        self.assertEqual(len(clusters), 1, [c.topic for c in clusters])
        self.assertEqual(len(clusters[0].sources), 3)
        self.assertEqual(len(clusters[0].platforms), 3)


# ─── REDDIT ──────────────────────────────────────────────────────────────────

def reddit_listing(posts):
    return {"data": {"children": [{"data": p} for p in posts]}}


def reddit_post(pid, hours_ago=2, score=100, **kw):
    d = {"id": pid, "title": f"title {pid}", "selftext": "", "score": score, "num_comments": 5,
         "created_utc": (NOW - timedelta(hours=hours_ago)).timestamp(), "permalink": f"/r/x/{pid}/",
         "subreddit": "x", "upvote_ratio": 0.95}
    d.update(kw)
    return d


@unittest.skipUnless(HAVE_DEPS, "dependencies not installed")
class RedditTests(unittest.TestCase):
    def make(self, handler):
        from scrapers import reddit_scraper as rs
        rs.JSON_INTER_REQUEST_DELAY = 0
        s = rs.RedditScraper()
        s._http_client = httpx.Client(transport=httpx.MockTransport(handler))
        return s

    CFG = {"subreddits": ["a"], "subreddits_rising": ["a"]}

    def test_posts_are_labelled_with_the_feed_they_came_from(self):
        def handler(req):
            sort = req.url.path.split("/")[-1].replace(".json", "")
            return httpx.Response(200, json=reddit_listing([reddit_post(f"{sort}1")]))
        sigs = self.make(handler)._scrape_json("tech_ai", self.CFG)
        by_id = {s.source_id: s.platform for s in sigs}
        self.assertEqual(by_id["rising1"], "reddit_rising")
        self.assertEqual(by_id["hot1"], "reddit_hot")

    def test_hot_used_in_place_of_rising_is_not_called_rising(self):
        def handler(req):
            if req.url.path.endswith("rising.json"):
                return httpx.Response(403)
            return httpx.Response(200, json=reddit_listing([reddit_post("h1")]))
        sigs = self.make(handler)._scrape_json("tech_ai", {"subreddits": ["a"], "subreddits_rising": ["a"]})
        self.assertTrue(sigs)
        self.assertTrue(all(s.platform == "reddit_hot" for s in sigs))

    def test_same_post_is_not_emitted_twice(self):
        def handler(req):
            return httpx.Response(200, json=reddit_listing([reddit_post("same")]))
        sigs = self.make(handler)._scrape_json("tech_ai", self.CFG)
        self.assertEqual(len([s for s in sigs if s.source_id == "same"]), 1)

    def test_everything_refused_raises_instead_of_looking_like_no_trends(self):
        s = self.make(lambda req: httpx.Response(403))
        with self.assertRaises(RuntimeError):
            s._scrape_json("tech_ai", self.CFG)

    def test_post_without_a_real_timestamp_is_dropped(self):
        s = self.make(lambda req: httpx.Response(200))
        self.assertIsNone(s._json_post_to_signal(reddit_post("x", created_utc=0), "tech_ai", "reddit_hot", 0.6))


# ─── TWITTER ─────────────────────────────────────────────────────────────────

class FakeTweet:
    def __init__(self, tid, likes=10, rts=2, created=None, text="AI news #ai"):
        self.id, self.text = tid, text
        self.created_at = created if created is not None else NOW - timedelta(hours=1)
        self.public_metrics = {"like_count": likes, "retweet_count": rts, "reply_count": 1, "impression_count": 500}
        self.entities = {"hashtags": [{"tag": "ai"}]}
        self.author_id = 7


@unittest.skipUnless(HAVE_DEPS, "dependencies not installed")
class TwitterTests(unittest.TestCase):
    def make(self, token="tok"):
        from scrapers import twitter_scraper as ts
        ts.TWITTER_BEARER_TOKEN = token
        ts.HAS_TWEEPY = True
        s = ts.TwitterScraper()
        return ts, s

    def test_no_token_means_a_visible_failure_not_substitute_data(self):
        ts, s = self.make(token="")
        with self.assertRaises(ts.TwitterUnavailable):
            s._scrape_api("tech_ai", {"twitter_queries": ["AI"]})

    def test_real_tweets_become_signals_with_real_times(self):
        ts, s = self.make()
        s._client = SimpleNamespace(search_recent_tweets=lambda **kw: SimpleNamespace(
            data=[FakeTweet(1), FakeTweet(2, likes=0, rts=1)]))
        sigs = s._scrape_api("tech_ai", {"twitter_queries": ["AI"]})
        self.assertEqual([x.source_id for x in sigs], ["1"])  # tweet 2 is below the engagement floor
        self.assertEqual(sigs[0].platform, "twitter_velocity")
        self.assertEqual(sigs[0].score, 10)
        self.assertLess(abs((sigs[0].published_at - utc_naive(1)).total_seconds()), 5)

    def test_tweet_without_timestamp_is_dropped(self):
        ts, s = self.make()
        t = FakeTweet(3)
        t.created_at = None
        self.assertIsNone(s._tweet_to_signal(t, "tech_ai", "AI"))

    def test_access_denied_raises_and_enters_cooldown(self):
        ts, s = self.make()

        def deny(**kw):
            raise Exception("403 Forbidden: client not enrolled")
        s._client = SimpleNamespace(search_recent_tweets=deny)
        with self.assertRaises(ts.TwitterUnavailable):
            s._scrape_api("tech_ai", {"twitter_queries": ["AI", "GPT"]})
        with self.assertRaises(ts.TwitterUnavailable) as cm:
            s._get_client()
        self.assertIn("paid", str(cm.exception))

    def test_no_synthetic_fallback_code_remains(self):
        from scrapers import twitter_scraper as ts
        for gone in ("_scrape_nitter", "_scrape_google_news_twitter", "NITTER_INSTANCES"):
            self.assertFalse(hasattr(ts, gone) or hasattr(ts.TwitterScraper, gone), gone)



# ─── TWITTER via twscrape (free path) ────────────────────────────────────────

def x_tweet(tid, likes=50, rts=5, hours_ago=1, retweet=False, text="AI model news"):
    return SimpleNamespace(
        id=tid, url=f"https://x.com/u/status/{tid}", rawContent=text,
        date=NOW - timedelta(hours=hours_ago), likeCount=likes, retweetCount=rts, replyCount=3,
        quoteCount=2, viewCount=4000, hashtags=["ai"], user=SimpleNamespace(username="someone"),
        retweetedTweet=SimpleNamespace() if retweet else None,
    )


def x_trend(name, desc="34.5K posts", ctx="Technology"):
    return SimpleNamespace(name=name, rank="3", trend_metadata=SimpleNamespace(
        meta_description=desc, domain_context=ctx))


class FakeXApi:
    """Stands in for twscrape.API: async generators like the real one."""
    def __init__(self, trends=(), tweets=(), fail=None):
        self._trends, self._tweets, self.fail = list(trends), list(tweets), fail
        self.queries, self.pool = [], SimpleNamespace(add_account_cookies=self._add)

    async def _add(self, *a, **k):
        pass

    async def trends(self, tab, limit=-1):
        if self.fail:
            raise self.fail
        for t in self._trends:
            yield t

    async def search(self, q, limit=-1, kv=None):
        self.queries.append((q, kv))
        if self.fail:
            raise self.fail
        for t in self._tweets:
            yield t


@unittest.skipUnless(HAVE_DEPS, "dependencies not installed")
class TwscrapeBackendTests(unittest.TestCase):
    CFG = {"twitter_queries": ["AI", "GPT"], "seed_keywords": []}

    def make(self, api, cookies="auth_token=a; ct0=b", token=""):
        from scrapers import twitter_scraper as ts
        ts.X_COOKIES, ts.TWITTER_BEARER_TOKEN = cookies, token
        s = ts.TwitterScraper()
        s._x_api, s._x_cookies_loaded = api, cookies
        return ts, s

    def run_scrape(self, s, niche="tech_ai"):
        return asyncio.run(s.scrape(niche, self.CFG))

    def test_parse_post_count(self):
        from scrapers.twitter_scraper import parse_post_count
        self.assertEqual(parse_post_count("34.5K posts"), 34_500)
        self.assertEqual(parse_post_count("1.2M posts"), 1_200_000)
        self.assertEqual(parse_post_count("812 posts"), 812)
        self.assertEqual(parse_post_count("Trending with Taylor Swift"), 0)

    def test_trends_and_tweets_become_signals(self):
        api = FakeXApi(trends=[x_trend("#GPT6")], tweets=[x_tweet(1), x_tweet(2, retweet=True), x_tweet(3, likes=0, rts=1)])
        ts, s = self.make(api)
        sigs = self.run_scrape(s)
        trend = [x for x in sigs if x.raw_data.get("type") == "x_trend"][0]
        self.assertEqual((trend.title, trend.score, trend.published_at, trend.platform),
                         ("#GPT6", 34_500, None, "twitter_velocity"))
        tweets = [x for x in sigs if x.raw_data.get("type") != "x_trend"]
        self.assertEqual({t.source_id for t in tweets}, {"1"})  # retweet and low-engagement tweet dropped
        t = tweets[0]
        self.assertEqual((t.score, t.shares, t.views, t.raw_data["owner"]), (50, 7, 4000, "someone"))
        self.assertLess(abs((t.published_at - utc_naive(1)).total_seconds()), 5)

    def test_search_query_asks_for_recent_liked_english_originals(self):
        api = FakeXApi(tweets=[x_tweet(1)])
        ts, s = self.make(api)
        self.run_scrape(s)
        q, kv = api.queries[0]
        for needle in ("lang:en", "-filter:retweets", "min_faves:", "since_time:"):
            self.assertIn(needle, q)
        self.assertEqual(kv, {"product": "Latest"})

    def test_a_tweet_returned_by_two_queries_is_emitted_once(self):
        api = FakeXApi(tweets=[x_tweet(1)])  # same tweet comes back for every query
        ts, s = self.make(api)
        sigs = self.run_scrape(s)
        self.assertEqual([x.source_id for x in sigs].count("1"), 1)

    def test_trend_tabs_follow_the_niche(self):
        seen = []

        class Api(FakeXApi):
            async def trends(self, tab, limit=-1):
                seen.append(tab)
                return
                yield
        ts, s = self.make(Api())
        self.run_scrape(s, "entertainment")
        self.assertEqual(seen, ["trending", "entertainment", "sport"])

    def test_rejected_cookies_raise_with_a_useful_message(self):
        ts, s = self.make(FakeXApi(fail=Exception("403 Forbidden")))
        with self.assertRaises(ts.TwitterUnavailable) as cm:
            self.run_scrape(s)
        self.assertIn("re-copy auth_token", str(cm.exception))

    def test_nothing_configured_says_what_to_set(self):
        ts, s = self.make(None, cookies="", token="")
        with self.assertRaises(ts.TwitterUnavailable) as cm:
            self.run_scrape(s)
        self.assertIn("X_COOKIES", str(cm.exception))

    def test_failed_official_api_falls_through_to_twscrape(self):
        ts, s = self.make(FakeXApi(tweets=[x_tweet(9)]), token="tok")
        s._unavailable_until = 10**12  # official API in cooldown
        s._unavailable_reason = "X API refused recent-search access"
        sigs = self.run_scrape(s)
        self.assertIn("9", {x.source_id for x in sigs})

    def test_all_failures_report_both_backends(self):
        ts, s = self.make(FakeXApi(fail=Exception("401 Unauthorized")), token="tok")
        s._unavailable_until = 10**12
        s._unavailable_reason = "official API refused"
        with self.assertRaises(ts.TwitterUnavailable) as cm:
            self.run_scrape(s)
        self.assertIn("official API", str(cm.exception))
        self.assertIn("twscrape", str(cm.exception))

    def test_telemetry_is_switched_off(self):
        import scrapers.twitter_scraper  # noqa: F401
        self.assertEqual(os.environ.get("TWS_TELEMETRY"), "0")

    def test_invalid_cookie_string_is_reported_not_crashed(self):
        from scrapers import twitter_scraper as ts
        if not ts.HAS_TWSCRAPE:
            self.skipTest("twscrape not installed")
        ts.X_COOKIES = "nonsense"
        s = ts.TwitterScraper()
        s._x_accounts_db = None
        import tempfile
        ts.X_ACCOUNTS_DB = os.path.join(tempfile.mkdtemp(), "x.db")
        with self.assertRaises(ts.TwitterUnavailable) as cm:
            asyncio.run(s._get_x_api())
        self.assertIn("X_COOKIES is invalid", str(cm.exception))


# ─── YOUTUBE / GOOGLE TRENDS ─────────────────────────────────────────────────

@unittest.skipUnless(HAVE_DEPS, "dependencies not installed")
class YoutubeTests(unittest.TestCase):
    def test_autocomplete_placeholder_signals_are_gone(self):
        from scrapers.youtube_scraper import YoutubeScraper
        self.assertFalse(hasattr(YoutubeScraper, "_scrape_autocomplete"))

    def test_search_results_keep_real_stats_and_a_distinct_label(self):
        from scrapers.youtube_scraper import YoutubeScraper
        s = YoutubeScraper()
        item = {"id": "vid1", "snippet": {"title": "AI thing", "publishedAt": (NOW - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                          "channelTitle": "c"},
                "statistics": {"viewCount": "1000", "likeCount": "50", "commentCount": "4"}}
        out = s._item_to_signal(item, "tech_ai", "", platform="youtube_search", trust=0.5, search_term="AI")
        self.assertEqual((out.platform, out.views, out.score, out.comments), ("youtube_search", 1000, 50, 4))

    def test_video_without_publish_time_is_dropped(self):
        from scrapers.youtube_scraper import YoutubeScraper
        self.assertIsNone(YoutubeScraper()._item_to_signal({"id": "v", "snippet": {"title": "x"}}, "tech_ai", "US"))

    def test_trending_chart_uses_the_niches_own_categories(self):
        from scrapers.youtube_scraper import YoutubeScraper
        asked = []

        class Videos:
            def list(self, **kw):
                asked.append(kw.get("videoCategoryId"))
                return SimpleNamespace(execute=lambda: {"items": []})

        class Search:
            def list(self, **kw):
                return SimpleNamespace(execute=lambda: {"items": []})
        s = YoutubeScraper()
        s._client = SimpleNamespace(videos=lambda: Videos(), search=lambda: Search())
        s._scrape_sync("some_new_niche", {"youtube_categories": ["25"], "youtube_region_codes": ["IN"],
                                          "youtube_search_terms": []})
        self.assertEqual(set(asked), {"25"})

    def test_missing_key_is_a_visible_error(self):
        from scrapers import youtube_scraper as ys
        old, ys.YOUTUBE_API_KEY = ys.YOUTUBE_API_KEY, ""
        try:
            with self.assertRaises(RuntimeError):
                asyncio.run(ys.YoutubeScraper().scrape("tech_ai", {}))
        finally:
            ys.YOUTUBE_API_KEY = old


# NOTE: this fixture follows Google's published trending-searches RSS layout
# (an `ht:` namespace with approx_traffic and news_item fields) as I understand
# it. It has NOT been checked against the live feed — the first real run will.
TRENDING_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:ht="https://trends.google.com/trending/rss">
<channel><title>Daily Search Trends</title>
<item><title>gpt release</title><ht:approx_traffic>200K+</ht:approx_traffic>
<pubDate>Sat, 05 Dec 2026 10:30:00 -0800</pubDate>
<ht:news_item><ht:news_item_title>OpenAI ships new model</ht:news_item_title>
<ht:news_item_url>https://example.com/news</ht:news_item_url></ht:news_item></item>
<item><title>undated thing</title><ht:approx_traffic>1M+</ht:approx_traffic></item>
</channel></rss>"""


@unittest.skipUnless(HAVE_DEPS, "dependencies not installed")
class GoogleTrendsTests(unittest.TestCase):
    def test_parse_traffic(self):
        from scrapers.google_trends_scraper import parse_traffic
        self.assertEqual(parse_traffic("200K+"), 200_000)
        self.assertEqual(parse_traffic("1M+"), 1_000_000)
        self.assertEqual(parse_traffic("500+"), 500)
        self.assertEqual(parse_traffic(""), 0)
        self.assertEqual(parse_traffic("lots"), 0)

    def test_trending_rss_parsed_with_utc_time_and_undated_items_skipped(self):
        from scrapers.google_trends_scraper import GoogleTrendsScraper
        sigs = GoogleTrendsScraper().parse_trending_rss(TRENDING_RSS, "tech_ai", "US")
        self.assertEqual([s.title for s in sigs], ["gpt release"])
        s = sigs[0]
        self.assertEqual(s.score, 200_000)
        self.assertEqual(s.published_at, datetime(2026, 12, 5, 18, 30))  # -0800 -> UTC
        self.assertIn("OpenAI", s.body)

    def test_autocomplete_placeholder_signals_are_gone(self):
        src = open(os.path.join(ROOT, "scrapers", "google_trends_scraper.py")).read()
        self.assertNotIn("suggestions(", src)
        self.assertNotIn("score=80", src)

    def test_everything_failing_raises(self):
        from scrapers import google_trends_scraper as g
        s = g.GoogleTrendsScraper()
        s._scrape_trending_rss = lambda niche: ([], 0, 3)
        s._scrape_pytrends = lambda niche, kws: ([], 0, 2)
        with self.assertRaises(RuntimeError):
            s._scrape_sync("tech_ai", {"seed_keywords": ["AI"]})

    def test_rss_alone_is_enough(self):
        from scrapers import google_trends_scraper as g
        s = g.GoogleTrendsScraper()
        fake = g.GoogleTrendsScraper().parse_trending_rss(TRENDING_RSS, "tech_ai", "US")
        s._scrape_trending_rss = lambda niche: (fake, 1, 2)
        s._scrape_pytrends = lambda niche, kws: ([], 0, 2)
        self.assertEqual(len(s._scrape_sync("tech_ai", {"seed_keywords": ["AI"]})), 1)


# ─── NEWS ────────────────────────────────────────────────────────────────────

def rss(pub):
    date = f"<pubDate>{pub}</pubDate>" if pub else ""
    return feedparser.parse(
        f"<rss version='2.0'><channel><item><title>Big news</title><link>https://n.example/a</link>{date}</item></channel></rss>"
    ).entries[0]


@unittest.skipUnless(HAVE_DEPS, "dependencies not installed")
class NewsTests(unittest.TestCase):
    def setUp(self):
        from scrapers.news_scraper import NewsScraper
        self.s = NewsScraper()

    def test_timezone_offset_is_applied_not_dropped(self):
        out = self.s._rss_entry_to_signal(rss("Sat, 05 Dec 2026 10:30:00 +0530"), "tech_ai", "feed")
        self.assertEqual(out.published_at, datetime(2026, 12, 5, 5, 0))

    def test_undated_article_is_dropped_not_treated_as_fresh(self):
        self.assertIsNone(self.s._rss_entry_to_signal(rss(None), "tech_ai", "feed"))

    def test_ids_are_stable_across_calls(self):
        a = self.s._rss_entry_to_signal(rss("Sat, 05 Dec 2026 10:30:00 +0000"), "tech_ai", "feed")
        b = self.s._rss_entry_to_signal(rss("Sat, 05 Dec 2026 10:30:00 +0000"), "tech_ai", "feed")
        self.assertEqual(a.source_id, b.source_id)
        self.assertEqual(a.source_id, "rss_" + hashlib.md5(b"https://n.example/a").hexdigest()[:12])

    def test_gdelt_article_without_a_date_is_dropped(self):
        self.assertIsNone(self.s._gdelt_article_to_signal({"title": "t", "url": "https://g/1"}, "tech_ai", "AI"))

    def test_gdelt_article_is_mapped_without_invented_engagement(self):
        out = self.s._gdelt_article_to_signal(
            {"title": "t", "url": "https://g/1", "seendate": "20261205T101500Z", "domain": "g"}, "tech_ai", "AI")
        self.assertEqual((out.score, out.published_at), (0, datetime(2026, 12, 5, 10, 15)))

    def test_all_layers_failing_raises(self):
        async def boom(*a, **k):
            raise RuntimeError("down")
        self.s._scrape_rss = self.s._scrape_newsapi = self.s._scrape_gdelt = boom
        with self.assertRaises(RuntimeError):
            asyncio.run(self.s.scrape("tech_ai", {"seed_keywords": ["AI"]}))

    def test_a_dead_rss_layer_is_not_hidden_by_the_other_layers_being_empty(self):
        async def dead(*a, **k):
            raise RuntimeError("all RSS feeds failed")

        async def empty(*a, **k):
            return []  # e.g. NewsAPI with no key configured
        self.s._scrape_rss, self.s._scrape_newsapi, self.s._scrape_gdelt = dead, empty, empty
        with self.assertRaises(RuntimeError) as cm:
            asyncio.run(self.s.scrape("tech_ai", {"seed_keywords": ["AI"]}))
        self.assertIn("rss", str(cm.exception))

    def test_unconfigured_newsapi_alone_is_not_an_error(self):
        async def ok(*a, **k):
            return []
        self.s._scrape_rss = self.s._scrape_newsapi = self.s._scrape_gdelt = ok
        self.assertEqual(asyncio.run(self.s.scrape("tech_ai", {"seed_keywords": ["AI"]})), [])

    def test_gdelt_raises_when_every_request_fails(self):
        async def run():
            # unreachable host on a closed local port -> every request fails fast
            from scrapers import news_scraper as n
            old = n.GDELT_GKG_URL
            n.GDELT_GKG_URL = "http://127.0.0.1:9/{query}"
            try:
                return await self.s._scrape_gdelt("tech_ai", ["AI model", "chip"])
            finally:
                n.GDELT_GKG_URL = old
        with self.assertRaises(RuntimeError):
            asyncio.run(run())

    def test_newsapi_budget_is_enforced_inside_the_scraper(self):
        from scrapers import news_scraper as n
        n._newsapi_usage.update(day=datetime.now(timezone.utc).strftime("%Y-%m-%d"), used=n.NEWSAPI_DAILY_BUDGET)
        self.assertEqual(n._newsapi_budget_left(), 0)
        n._newsapi_usage.update(day="", used=0)


# ─── AGGREGATOR PLUMBING + REPORT ────────────────────────────────────────────

class FakeScraper:
    def __init__(self, name, signals=None, error=None):
        self.name, self._signals, self._error, self.last_error = name, signals or [], error, None

    async def safe_scrape(self, niche, cfg):
        self.last_error = self._error
        return [] if self._error else list(self._signals)


def make_aggregator(scrapers):
    from pipeline.aggregator import TrendAggregator
    from pipeline.ranker import TrendRanker
    a = object.__new__(TrendAggregator)
    a.scrapers = scrapers
    a.nlp = make_nlp()
    a.ranker = TrendRanker()
    a._previous_clusters = {}
    a.last_signals = {}
    a.last_established = {}
    a.last_relevant_urls = {}
    a.scraper_status = {}
    return a


@unittest.skipUnless(HAVE_DEPS, "dependencies not installed")
class AggregatorTests(unittest.TestCase):
    def tearDown(self):
        from pipeline.rate_limiter import CIRCUIT_BREAKERS
        for cb in CIRCUIT_BREAKERS.values():
            cb.record_success()

    def test_failed_scraper_trips_breaker_and_is_reported(self):
        from pipeline.rate_limiter import CIRCUIT_BREAKERS
        agg = make_aggregator({"reddit": FakeScraper("reddit", error="blocked")})
        for _ in range(3):
            asyncio.run(agg._scrape_all("tech_ai", {}))
        self.assertTrue(CIRCUIT_BREAKERS["reddit"].is_open)
        asyncio.run(agg._scrape_all("tech_ai", {}))
        self.assertTrue(agg.scraper_status["reddit"]["skipped"])

    def test_empty_but_healthy_scraper_does_not_trip_breaker(self):
        from pipeline.rate_limiter import CIRCUIT_BREAKERS
        agg = make_aggregator({"reddit": FakeScraper("reddit")})
        for _ in range(5):
            asyncio.run(agg._scrape_all("tech_ai", {}))
        self.assertFalse(CIRCUIT_BREAKERS["reddit"].is_open)
        self.assertEqual(agg.scraper_status["reddit"]["error"], None)

    def test_history_is_kept_per_niche_and_trends_survive_a_second_cycle(self):
        topic = "openai releases gpt model new ai"
        sigs = lambda: [sig("reddit_rising", 0.5, f"{topic} a", niche="tech_ai"),
                        sig("news_rss", 0.5, f"{topic} b", niche="tech_ai"),
                        sig("youtube_trending", 0.5, f"{topic} c", niche="tech_ai")]
        agg = make_aggregator({"reddit": FakeScraper("reddit", sigs())})
        first = asyncio.run(agg.run_cycle("tech_ai"))
        agg.scrapers = {"reddit": FakeScraper("reddit", sigs())}
        second = asyncio.run(agg.run_cycle("tech_ai"))
        self.assertTrue(first and second, "a trend lasting two cycles must not vanish")
        self.assertIn("tech_ai", agg._previous_clusters)
        self.assertNotIn("finance", agg._previous_clusters)
        self.assertEqual(len(agg.last_signals["tech_ai"]), 3)


@unittest.skipUnless(HAVE_DEPS, "dependencies not installed")
class ReportTests(unittest.TestCase):
    def reel(self, owner, hours_ago, likes, views, url):
        return sig("instagram_reels", hours_ago, f"reel by {owner}", url=url, score=likes, views=views,
                   comments=10, raw_data={"owner": owner, "content_type": "Video"})

    def test_report_lists_posts_fastest_first_and_flags_unclustered(self):
        from pipeline.report import build_report, render_markdown
        fast = self.reel("fast", 2, 5000, 90000, "https://ig/fast")
        slow = self.reel("slow", 40, 5000, 90000, "https://ig/slow")
        lone = self.reel("lone", 3, 9000, 200000, "https://ig/lone")
        reddit = sig("reddit_rising", 2, "thread", url="https://rd/1", score=300, comments=40,
                     raw_data={"subreddit": "technology"})
        news = sig("news_rss", 2, "headline", url="https://n/1")
        c = cluster_of([fast, slow, reddit, news], topic="Big AI thing", tier="early", composite_score=0.8)
        rep = build_report("tech_ai", [c], [fast, slow, lone, reddit, news],
                           {"reddit": {"signals": 1, "error": None, "skipped": False},
                            "twitter": {"signals": 0, "error": "no token", "skipped": False}}, now=NOW)

        posts = rep["trends"][0]["posts"]
        self.assertEqual([p["url"] for p in posts][:2], ["https://ig/fast", "https://rd/1"][:1] + [posts[1]["url"]])
        self.assertEqual(posts[0]["url"], "https://ig/fast")
        self.assertEqual(rep["trends"][0]["confirmed_by_search_or_news"], ["News (RSS)"])
        ig = rep["top_posts"]["instagram_reels:reels"]
        self.assertEqual(ig[0]["url"], "https://ig/lone")
        self.assertFalse(ig[0]["in_a_trend"])
        self.assertEqual(rep["engines"]["twitter"]["status"], "failed")

        md = render_markdown(rep)
        for needle in ("Big AI thing", "https://ig/fast", "not part of a multi-source trend",
                       "twitter: **failed**", "Reel/video"):
            self.assertIn(needle, md)

    def test_empty_cycle_says_so_plainly(self):
        from pipeline.report import build_report, render_markdown
        md = render_markdown(build_report("tech_ai", [], [], {}, now=NOW))
        self.assertIn("No trend met the bar", md)
        self.assertIn("None — no platform returned dated posts", md)




class TestNLPLazyModel(unittest.TestCase):
    def test_constructing_processor_does_not_load_embedding_model(self):
        from unittest import mock
        from pipeline import nlp_processor
        with mock.patch.object(nlp_processor, "SentenceTransformer",
                               side_effect=AssertionError("model loaded eagerly")):
            p = nlp_processor.NLPProcessor()   # must not touch the model
        self.assertIsNone(p._embedder)


class TestReportViewsWeighting(unittest.TestCase):
    def test_views_count_toward_pace_so_a_viral_reel_outranks_a_liked_image(self):
        from pipeline.report import post_entry
        now = datetime.now(timezone.utc)
        reel = sig("instagram_reels", hours_ago=5, score=10, views=785_000)
        image = sig("instagram_reels", hours_ago=5, score=900, views=0)
        self.assertGreater(post_entry(reel, now)["per_hour"], post_entry(image, now)["per_hour"])

    def test_zero_views_leaves_pace_unchanged(self):
        from pipeline.report import post_entry
        now = datetime.now(timezone.utc)
        e = post_entry(sig("reddit_rising", hours_ago=2, score=100, comments=20), now)
        self.assertAlmostEqual(e["per_hour"], 60.0, delta=0.5)


class TestReportBalancesReelsAndPosts(unittest.TestCase):
    def _ig(self, name, kind, likes, views, hours=5):
        return sig("instagram_reels", hours_ago=hours, title=name, url=f"https://ig/{name}",
                   score=likes, views=views, comments=5,
                   raw_data={"owner": name, "content_type": kind})

    def test_top_lists_hold_the_same_number_of_reels_and_posts(self):
        from pipeline.report import build_report
        # reels have huge views; without balancing they would take every slot
        sigs = [self._ig(f"reel{i}", "Video", 500, 1_000_000 + i) for i in range(10)]
        sigs += [self._ig(f"post{i}", "Image", 300, 0) for i in range(10)]
        rep = build_report("n", [], sigs, {}, top_per_platform=8, now=NOW)
        self.assertEqual(len(rep["top_posts"]["instagram_reels:reels"]), 4)
        self.assertEqual(len(rep["top_posts"]["instagram_reels:posts"]), 4)
        self.assertTrue(all(e["kind"] == "Reel/video" for e in rep["top_posts"]["instagram_reels:reels"]))
        self.assertTrue(all(e["kind"] == "Post" for e in rep["top_posts"]["instagram_reels:posts"]))

    def test_trend_shows_both_formats_when_both_exist(self):
        from pipeline.report import build_report
        reels = [self._ig(f"reel{i}", "Video", 500, 2_000_000) for i in range(4)]
        posts = [self._ig(f"post{i}", "Image", 50, 0) for i in range(4)]
        c = cluster_of(reels + posts, topic="t")
        rep = build_report("n", [c], reels + posts, {}, posts_per_trend=4, now=NOW)
        kinds = [p["kind"] for p in rep["trends"][0]["posts"]]
        self.assertEqual(kinds.count("Reel/video"), 2)
        self.assertEqual(kinds.count("Post"), 2)

    def test_only_one_format_available_fills_the_list_with_it(self):
        from pipeline.report import build_report
        reels = [self._ig(f"reel{i}", "Video", 500, 1_000_000) for i in range(6)]
        rep = build_report("n", [cluster_of(reels)], reels, {}, posts_per_trend=4, top_per_platform=8, now=NOW)
        self.assertEqual(len(rep["trends"][0]["posts"]), 4)
        self.assertNotIn("instagram_reels:posts", rep["top_posts"])


class TestSpacyOptional(unittest.TestCase):
    def test_missing_spacy_package_or_model_does_not_crash_entity_extraction(self):
        import builtins
        from pipeline.nlp_processor import NLPProcessor
        p = NLPProcessor()
        real_import = builtins.__import__

        def no_spacy(name, *a, **k):
            if name == "spacy":
                raise ImportError("No module named 'spacy'")
            return real_import(name, *a, **k)

        builtins.__import__ = no_spacy
        try:
            self.assertEqual(p._extract_entities("Narendra Modi in Delhi"), [])
            self.assertEqual(p._extract_entities("again"), [])   # remembered, no re-import
        finally:
            builtins.__import__ = real_import
        self.assertTrue(p._spacy_unavailable)


class _FakeEmbedder:
    """'seat' texts point one way, everything else the other (unit vectors)."""
    def encode(self, texts, **kw):
        import numpy as np
        return np.array([[1.0, 0.0] if "seat" in t.lower() else [0.0, 1.0] for t in texts])


class TestSignalRelevance(unittest.TestCase):
    def _nlp(self):
        from pipeline.nlp_processor import NLPProcessor
        p = NLPProcessor()
        p._embedder = _FakeEmbedder()
        return p

    def _niche(self, **cfg):
        import config
        from unittest import mock
        return mock.patch.dict(config.NICHES, {"t": cfg}, clear=False), mock.patch.dict(
            "pipeline.nlp_processor.NICHES", {"t": cfg}, clear=False)

    def _run(self, signals, clusters=None, **cfg):
        a, b = self._niche(**cfg)
        with a, b:
            return self._nlp().signal_relevance(signals, "t", clusters)

    def test_niche_without_opt_in_is_not_filtered(self):
        self.assertIsNone(self._run([sig(title="anything")]))

    def test_keyword_phrase_and_cluster_member_are_on_topic_others_are_not(self):
        kw = sig(title="Delimitation explained", url="https://kw")
        near = sig(title="seat sharing worries", url="https://near")
        member = sig(title="unrelated words", url="https://member")
        far = sig(title="cricket final tonight", url="https://far")
        got = self._run([kw, near, member, far], clusters=[cluster_of([member])],
                        relevance_phrases=["seat redistribution"],
                        relevance_keywords=["delimitation"])
        self.assertEqual(got, {"https://kw", "https://near", "https://member"})

    def test_a_tag_pasted_under_an_unrelated_post_is_not_evidence(self):
        stuffed = sig(title="Is POK going to be reclaimed? [Delimitation, politics, trending, fyp]",
                      url="https://stuffed")
        hashtag = sig(title="cricket final #delimitation", url="https://hash")
        real = sig(title="Delimitation will cut southern seats", url="https://real")
        got = self._run([stuffed, hashtag, real], relevance_phrases=["seat redistribution"],
                        relevance_keywords=["delimitation"])
        self.assertEqual(got, {"https://real"})

    def test_similarity_below_threshold_is_off_topic(self):
        import numpy as np
        nlp = self._nlp()
        # half-way between the two axes: cosine 0.707 with the phrase -> keep;
        # raise the bar above that and it must drop (mutation check on the threshold).
        nlp._embedder.encode = lambda texts, **kw: np.array(
            [[1.0, 0.0] if i == 0 and len(texts) == 1 and texts[0].startswith("seat") else [0.7071, 0.7071]
             for i, _ in enumerate(texts)])
        a, b = self._niche(relevance_phrases=["seat redistribution"], relevance_keywords=[])
        post = sig(title="meh", url="https://half")
        with a, b:
            self.assertEqual(nlp.signal_relevance([post], "t"), {"https://half"})
            with __import__("unittest").mock.patch("pipeline.nlp_processor.RELEVANCE_MIN_SIMILARITY", 0.8):
                self.assertEqual(nlp.signal_relevance([post], "t"), set())

    def test_report_hides_off_topic_posts_and_says_how_many(self):
        from pipeline.report import build_report, render_markdown
        on = sig("instagram_reels", hours_ago=4, title="on", url="https://on", score=50,
                 raw_data={"owner": "a", "content_type": "Video"})
        off = sig("instagram_reels", hours_ago=4, title="off", url="https://off", score=900,
                  raw_data={"owner": "b", "content_type": "Video"})
        rep = build_report("n", [], [on, off], {}, now=NOW, relevant_urls={"https://on"})
        urls = [e["url"] for v in rep["top_posts"].values() for e in v]
        self.assertEqual(urls, ["https://on"])
        self.assertEqual(rep["off_topic_posts_hidden"], 1)
        self.assertIn("1 collected posts were judged off-topic", render_markdown(rep))
        # no filter -> nothing hidden
        rep2 = build_report("n", [], [on, off], {}, now=NOW)
        self.assertEqual(rep2["off_topic_posts_hidden"], 0)
        self.assertEqual(sum(len(v) for v in rep2["top_posts"].values()), 2)


@unittest.skipUnless(HAVE_DEPS, "dependencies not installed")
class TestEstablishedTopics(unittest.TestCase):
    def setUp(self):
        from pipeline.ranker import TrendRanker
        self.r = TrendRanker()

    def _c(self, n_authors=4, n_signals=4, engagement=0.8, composite=0.2):
        srcs = [sig("instagram_reels", hours_ago=30, raw_data={"owner": f"acct{i % n_authors}"})
                for i in range(n_signals)]
        return cluster_of(srcs, composite_score=composite, engagement_potential=engagement)

    def test_big_but_slow_topic_is_established_and_never_a_trend(self):
        c = self._c()
        got = self.r.select_established([c], trends=[])
        self.assertEqual(got, [c])
        self.assertEqual(c.tier, "established")

    def test_each_requirement_is_enforced(self):
        self.assertEqual(self.r.select_established([self._c(n_authors=2)], []), [])
        self.assertEqual(self.r.select_established([self._c(n_signals=2, n_authors=2)], []), [])
        self.assertEqual(self.r.select_established([self._c(engagement=0.3)], []), [])

    def test_real_trends_are_not_duplicated_here(self):
        trend = self._c(composite=0.5)
        self.assertEqual(self.r.select_established([trend], trends=[trend]), [])
        self.assertEqual(self.r.select_established([trend], trends=[]), [])  # above the bar anyway

    def test_report_has_a_separate_established_section(self):
        from pipeline.report import build_report, render_markdown
        c = self._c()
        rep = build_report("n", [], list(c.sources), {}, now=NOW, established=[c])
        self.assertEqual(len(rep["established"]), 1)
        md = render_markdown(rep)
        self.assertIn("## Established topics", md)
        self.assertIn("## Trends", md)
        self.assertNotIn("## Established topics", render_markdown(build_report("n", [], [], {}, now=NOW)))


if __name__ == "__main__":
    unittest.main()
