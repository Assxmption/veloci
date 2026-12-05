"""
Tests for the NLP relevance score and the ranker's Instagram consensus rule.

These run the REAL pipeline/nlp_processor.py and pipeline/ranker.py. Only the
heavy model libraries (sentence-transformers, vaderSentiment, spaCy) are stubbed
when absent, and NLPProcessor is built without loading any model. Needs numpy
and scikit-learn (both in requirements.txt); skipped otherwise.

Run:  python -m unittest discover -s tests -v
"""

import os
import sys
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import numpy as np
    import sklearn  # noqa: F401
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
    _stub_if_missing("vaderSentiment")
    _stub_if_missing("vaderSentiment.vaderSentiment", SentimentIntensityAnalyzer=object)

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


def _signal(platform, owner=None, quality=1.0, relevance=None, i=[0]):
    from scrapers.base import RawSignal
    i[0] += 1
    raw = {}
    if owner:
        raw["owner"] = owner
    if relevance is not None:
        raw["relevance"] = relevance
    return RawSignal(platform=platform, source_id=f"s{i[0]}", url=f"u{i[0]}",
                     title=f"title {i[0]}", quality=quality, raw_data=raw)


@unittest.skipUnless(HAVE_DEPS, "numpy / scikit-learn not installed")
class RankerConsensusTests(unittest.TestCase):
    def setUp(self):
        from pipeline.ranker import TrendRanker
        from config import PLATFORM_TRUST
        self.ranker = TrendRanker()
        self.trust = PLATFORM_TRUST
        self.top4 = sum(sorted(PLATFORM_TRUST.values(), reverse=True)[:4])

    def score(self, signals):
        return self.ranker._compute_cross_platform(types.SimpleNamespace(sources=signals))

    def test_three_distinct_good_accounts_confirm_the_topic(self):
        sigs = [_signal("news_rss")] + [_signal("instagram_reels", o) for o in ("a", "b", "c")]
        expected = (self.trust["news_rss"] + self.trust["instagram_reels"]) / self.top4
        self.assertAlmostEqual(self.score(sigs), round(expected, 4), places=4)

    def test_two_accounts_are_not_enough(self):
        sigs = [_signal("news_rss")] + [_signal("instagram_reels", o) for o in ("a", "b")]
        self.assertAlmostEqual(self.score(sigs), round(self.trust["news_rss"] / self.top4, 4), places=4)

    def test_one_account_posting_many_times_cannot_confirm(self):
        sigs = [_signal("news_rss")] + [_signal("instagram_reels", "same") for _ in range(10)]
        self.assertAlmostEqual(self.score(sigs), round(self.trust["news_rss"] / self.top4, 4), places=4)

    def test_off_topic_or_low_quality_posts_do_not_count(self):
        sigs = [_signal("news_rss"),
                _signal("instagram_reels", "a"),
                _signal("instagram_reels", "b", relevance=0.05),
                _signal("instagram_reels", "c", quality=0.1)]
        self.assertAlmostEqual(self.score(sigs), round(self.trust["news_rss"] / self.top4, 4), places=4)

    def test_other_platforms_are_unaffected(self):
        sigs = [_signal("news_rss"), _signal("reddit_rising")]
        expected = (self.trust["news_rss"] + self.trust["reddit_rising"]) / self.top4
        self.assertAlmostEqual(self.score(sigs), round(expected, 4), places=4)


@unittest.skipUnless(HAVE_DEPS, "numpy / scikit-learn not installed")
class NlpRelevanceTests(unittest.TestCase):
    def setUp(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from pipeline.nlp_processor import NLPProcessor

        class _Sentiment:
            def polarity_scores(self, _t):
                return {"compound": 0.0}

        self.p = object.__new__(NLPProcessor)  # no model is loaded
        self.p._tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.p._sentiment = _Sentiment()
        self.p._spacy = None

    def test_relevance_is_cosine_to_cluster_centre_and_instagram_only(self):
        sigs = [_signal("instagram_reels", "a"), _signal("instagram_reels", "b"),
                _signal("instagram_reels", "c"), _signal("news_rss")]
        for s in sigs:
            s.niche = "tech_ai"
        texts = ["model release news", "model release update", "unrelated cooking video", "model release story"]
        emb = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        clusters = self.p._build_clusters(sigs, texts, emb, np.array([0, 0, 0, 0]))
        self.assertEqual(len(clusters), 1)
        rel = [s.raw_data.get("relevance") for s in sigs]
        self.assertGreater(rel[0], 0.7)
        self.assertAlmostEqual(rel[0], rel[1], places=4)
        self.assertLess(rel[2], 0.6, "the off-topic post must score clearly lower")
        self.assertIsNone(rel[3], "non-Instagram signals get no relevance score")


if __name__ == "__main__":
    unittest.main()
