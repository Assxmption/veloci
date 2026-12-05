"""Tests for the text-only post-quality helpers. Run: python -m unittest discover -s tests -v"""

import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scrapers import post_quality as pq  # noqa: E402


def sig(owner, quality=1.0, relevance=None):
    raw = {"owner": owner}
    if relevance is not None:
        raw["relevance"] = relevance
    return SimpleNamespace(raw_data=raw, quality=quality)


class MarkupTests(unittest.TestCase):
    def test_strip_markup_removes_tags_mentions_urls_but_keeps_lines(self):
        text = "Big news @someone https://x.co/a\n#ai #tech\nSecond line  here"
        self.assertEqual(pq.strip_markup(text), "Big news\nSecond line here")

    def test_word_count_ignores_digits_emoji_and_tags(self):
        self.assertEqual(pq.body_word_count("🔥🔥 2024 #viral #fyp a b"), 0)
        self.assertEqual(pq.body_word_count("OpenAI shipped it #ai"), 3)

    def test_extract_hashtags_merges_caption_and_explicit(self):
        self.assertEqual(pq.extract_hashtags("x #AI #tech", ["#AI", "gpt"]), {"ai", "tech", "gpt"})


class StuffingQualityTests(unittest.TestCase):
    def test_normal_caption_is_untouched(self):
        self.assertEqual(pq.stuffing_quality(3, 8), 1.0)

    def test_many_tags_few_words_is_very_low(self):
        self.assertLess(pq.stuffing_quality(20, 5), 0.25)

    def test_mild_overuse_is_a_small_penalty(self):
        self.assertAlmostEqual(pq.stuffing_quality(10, 15), 0.86, places=2)

    def test_more_tags_than_words_is_penalised(self):
        self.assertAlmostEqual(pq.stuffing_quality(12, 6), 0.72 * 0.6, places=2)

    def test_always_within_bounds(self):
        for tags in (0, 5, 30, 200):
            for words in (0, 2, 50):
                self.assertTrue(0.05 <= pq.stuffing_quality(tags, words) <= 1.0)


class DuplicateTests(unittest.TestCase):
    def test_copies_collapse_to_the_highest_engagement_one(self):
        bodies = ["Huge news today everyone talks", "HUGE news today, everyone talks!", "Something else entirely here now"]
        self.assertEqual(pq.find_duplicate_posts(bodies, [5, 50, 1]), {0})

    def test_short_captions_never_count_as_duplicates(self):
        self.assertEqual(pq.find_duplicate_posts(["Wow", "Wow"], [1, 2]), set())


class ConfirmingAccountsTests(unittest.TestCase):
    def test_counts_distinct_accounts_only(self):
        signals = [sig("a"), sig("A"), sig("b"), sig("a")]
        self.assertEqual(pq.confirming_accounts(signals, 0.25, 0.35), 2)

    def test_low_quality_and_low_relevance_posts_do_not_count(self):
        signals = [sig("a"), sig("b", quality=0.1), sig("c", relevance=0.1), sig("d", relevance=0.6)]
        self.assertEqual(pq.confirming_accounts(signals, 0.25, 0.35), 2)  # a and d

    def test_missing_owner_never_counts(self):
        self.assertEqual(pq.confirming_accounts([sig(""), sig(None)], 0.25, 0.35), 0)


if __name__ == "__main__":
    unittest.main()
