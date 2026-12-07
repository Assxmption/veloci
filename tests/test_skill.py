"""The Claude skill must stay valid and only document commands/niches that exist."""

import os
import re
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
SKILL = os.path.join(ROOT, ".claude", "skills", "veloci-trends", "SKILL.md")


class TestSkill(unittest.TestCase):
    def setUp(self):
        self.text = open(SKILL, encoding="utf-8").read()

    def test_frontmatter_is_valid(self):
        m = re.match(r"^---\nname: ([a-z0-9-]+)\ndescription: (.+)\n---\n", self.text)
        self.assertIsNotNone(m, "missing or malformed frontmatter")
        self.assertEqual(m.group(1), "veloci-trends")
        self.assertLessEqual(len(m.group(2)), 1024)

    def test_every_documented_flag_exists_in_main(self):
        main = open(os.path.join(ROOT, "main.py"), encoding="utf-8").read()
        for flag in set(re.findall(r"python main\.py (--[a-z-]+)", self.text)):
            self.assertIn(f'"{flag}"', main, f"{flag} is documented but not defined in main.py")

    def test_documented_niches_exist(self):
        from config import NICHES
        listed = re.search(r"Niches: (.+?) \(see", self.text).group(1)
        for n in re.findall(r"`([a-z_]+)`", listed):
            self.assertIn(n, NICHES)

    def test_contains_no_secret_shaped_strings(self):
        for pat in (r"apify_api_[A-Za-z0-9]{10,}", r"AIza[0-9A-Za-z_-]{30,}", r"auth_token=[0-9a-f]{10,}"):
            self.assertIsNone(re.search(pat, self.text))

    def test_safety_rules_are_present(self):
        for needle in ("Never log in for the user", "third-party scraping toolkits", "public http(s) pages"):
            self.assertIn(needle, self.text)


if __name__ == "__main__":
    unittest.main()
