"""Tests for the safety/ helpers and the YouTube transcript reader (no real network)."""

import os
import stat
import sys
import tempfile
import unittest
from unittest import mock

import httpx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from safety.urls import UnsafeURL, host_matches, normalize_public_http_url, resolve_public_addresses
from safety.secrets import scrub_secrets
from safety.files import PrivatePathError, atomic_write_private
from safety import fetch as fetch_mod
from scrapers import youtube_transcript as yt


class TestPublicUrls(unittest.TestCase):
    def test_public_urls_pass_and_get_a_scheme(self):
        self.assertEqual(normalize_public_http_url("example.com/a?b=1"), "https://example.com/a?b=1")
        self.assertEqual(normalize_public_http_url("http://8.8.8.8/x"), "http://8.8.8.8/x")

    def test_private_local_and_tricky_targets_are_refused(self):
        bad = [
            "", "   ", "file:///etc/passwd", "ftp://example.com", "javascript:alert(1)",
            "http://localhost/", "http://127.0.0.1/", "http://10.0.0.5/", "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",      # cloud metadata
            "http://metadata.google.internal/", "http://[::1]/", "http://2130706433/",
            "http://0x7f.0.0.1/", "http://user:pw@example.com/", "http://exa mple.com/",
            "http://intranet/", "http://printer.local/", "https://example.com\\@evil.test",
        ]
        for u in bad:
            with self.subTest(url=u):
                with self.assertRaises(UnsafeURL):
                    normalize_public_http_url(u)

    def test_host_matches_rejects_lookalikes(self):
        self.assertTrue(host_matches("https://www.youtube.com/watch?v=x", "youtube.com"))
        self.assertTrue(host_matches("https://youtu.be/abc", "youtube.com", "youtu.be"))
        self.assertFalse(host_matches("https://youtube.com.evil.test/", "youtube.com"))
        self.assertFalse(host_matches("https://youtube.com@evil.test/", "youtube.com"))
        self.assertFalse(host_matches("https://evilyoutube.com/", "youtube.com"))
        self.assertFalse(host_matches("javascript://youtube.com/", "youtube.com"))

    def test_dns_answers_pointing_inside_the_network_are_refused(self):
        fake = lambda *a, **k: [(2, 1, 6, "", ("10.1.2.3", 443))]
        with mock.patch("socket.getaddrinfo", fake):
            with self.assertRaises(UnsafeURL):
                resolve_public_addresses("sneaky.example.com")
        ok = lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 443))]
        with mock.patch("socket.getaddrinfo", ok):
            self.assertEqual(resolve_public_addresses("example.com"), ["93.184.216.34"])


class TestScrub(unittest.TestCase):
    def test_secrets_never_survive(self):
        text = (
            "GET https://user:hunter2@host.test/p?api_key=ABC123&x=1 failed; "
            "Authorization: Bearer abcdefghijklmnop123456 apify_api_Abcdefgh1234567 "
            "AIzaSyA1234567890abcdefghijklmnopqrstuvw cookie auth_token=deadbeef; ct0=cafe123\n"
            "X_COOKIES=auth_token=zzz; ct0=yyy\nAPIFY_TOKEN=apify_api_secretvalue12345"
        )
        out = scrub_secrets(text)
        for secret in ("hunter2", "ABC123", "abcdefghijklmnop123456", "Abcdefgh1234567",
                       "A1234567890abcdef", "deadbeef", "cafe123", "zzz", "secretvalue12345"):
            self.assertNotIn(secret, out)
        self.assertIn("host.test", out)  # useful context is kept


class TestPrivateFiles(unittest.TestCase):
    def test_written_private_and_atomic(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "sub", "secret.json")
            atomic_write_private(p, "{}")
            self.assertEqual(open(p).read(), "{}")
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(os.stat(p).st_mode), 0o600)
            self.assertEqual([f for f in os.listdir(os.path.dirname(p)) if f.startswith(".tmp-")], [])

    @unittest.skipUnless(hasattr(os, "symlink"), "needs symlinks")
    def test_refuses_to_write_through_a_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            victim = os.path.join(d, "victim.txt")
            open(victim, "w").write("keep")
            link = os.path.join(d, "link.json")
            os.symlink(victim, link)
            with self.assertRaises(PrivatePathError):
                atomic_write_private(link, "pwned")
            self.assertEqual(open(victim).read(), "keep")


def _client(routes):
    def handler(request: httpx.Request) -> httpx.Response:
        return routes[str(request.url)]()
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)


PUBLIC = lambda host, port=443: ["93.184.216.34"]


class TestSafeFetch(unittest.TestCase):
    def test_reads_html_as_text_without_scripts(self):
        page = "<html><head><title> Hi </title></head><body><script>evil()</script><p>Hello &amp; welcome</p></body></html>"
        c = _client({"https://example.com/": lambda: httpx.Response(200, text=page, headers={"content-type": "text/html"})})
        out = fetch_mod.fetch_public_text("https://example.com/", client=c, resolver=PUBLIC)
        self.assertEqual(out["title"], "Hi")
        self.assertIn("Hello & welcome", out["text"])
        self.assertNotIn("evil", out["text"])

    def test_redirect_to_a_private_address_is_blocked(self):
        c = _client({"https://example.com/": lambda: httpx.Response(302, headers={"location": "http://169.254.169.254/latest/"})})
        with self.assertRaises(UnsafeURL):
            fetch_mod.fetch_public_text("https://example.com/", client=c, resolver=PUBLIC)

    def test_hostname_resolving_to_private_space_is_blocked_before_any_request(self):
        def private(host, port=443):
            raise UnsafeURL("resolves to a non-public address")
        called = []
        c = _client({"https://rebind.test/": lambda: called.append(1) or httpx.Response(200, text="x")})
        with self.assertRaises(UnsafeURL):
            fetch_mod.fetch_public_text("https://rebind.test/", client=c, resolver=private)
        self.assertEqual(called, [])

    def test_oversized_binary_and_redirect_loops_are_refused(self):
        big = _client({"https://a.test/": lambda: httpx.Response(200, content=b"x" * (fetch_mod.MAX_BYTES + 10),
                                                                  headers={"content-type": "text/plain"})})
        with self.assertRaises(fetch_mod.FetchError):
            fetch_mod.fetch_public_text("https://a.test/", client=big, resolver=PUBLIC)
        binary = _client({"https://a.test/": lambda: httpx.Response(200, content=b"\x00\x01", headers={"content-type": "application/octet-stream"})})
        with self.assertRaises(fetch_mod.FetchError):
            fetch_mod.fetch_public_text("https://a.test/", client=binary, resolver=PUBLIC)
        loop = _client({"https://a.test/": lambda: httpx.Response(302, headers={"location": "https://a.test/"})})
        with self.assertRaises(fetch_mod.FetchError):
            fetch_mod.fetch_public_text("https://a.test/", client=loop, resolver=PUBLIC)


VTT = """WEBVTT

1
00:00:00.000 --> 00:00:02.000
Hello <c>world</c>

2
00:00:02.000 --> 00:00:04.000
Hello world

3
00:00:04.000 --> 00:00:06.000
Delimitation &amp; seats
"""


class TestTranscript(unittest.TestCase):
    def test_target_must_be_a_youtube_id_or_link(self):
        self.assertEqual(yt.video_url("jNQXAC9IVRw"), "https://www.youtube.com/watch?v=jNQXAC9IVRw")
        self.assertTrue(yt.video_url("https://youtu.be/jNQXAC9IVRw").startswith("https://youtu.be/"))
        for bad in ("https://youtube.com.evil.test/watch?v=x", "https://example.com/", "--exec=calc", "; rm -rf /", ""):
            with self.subTest(bad=bad):
                with self.assertRaises(yt.TranscriptError):
                    yt.video_url(bad)

    def test_vtt_becomes_clean_deduplicated_text(self):
        self.assertEqual(yt.vtt_to_text(VTT), "Hello world\nDelimitation & seats")

    def test_ytdlp_is_run_without_a_shell_cookies_config_or_our_secrets(self):
        argv = yt._argv("--dump-json", "https://youtu.be/jNQXAC9IVRw")
        for flag in ("--ignore-config", "--no-plugin-dirs", "--no-cookies-from-browser", "--no-playlist"):
            self.assertIn(flag, argv)
        self.assertEqual(argv[1:3], ["-m", "yt_dlp"])
        with mock.patch.dict(os.environ, {"APIFY_TOKEN": "s3cret", "X_COOKIES": "c", "YOUTUBE_API_KEY": "k", "PATH": "/bin"}):
            env = yt._clean_env()
        self.assertEqual(set(env) & {"APIFY_TOKEN", "X_COOKIES", "YOUTUBE_API_KEY"}, set())
        self.assertEqual(env["PATH"], "/bin")

    def test_read_video_with_a_fake_ytdlp(self):
        calls = []

        def fake_run(argv, cwd=None, timeout=0):
            calls.append(argv)
            assert "shell" not in argv
            if "--dump-json" in argv:
                return '{"webpage_url":"https://www.youtube.com/watch?v=jNQXAC9IVRw","title":"T","channel":"C","view_count":5,"upload_date":"20261201"}\n'
            open(os.path.join(cwd, "jNQXAC9IVRw.en.vtt"), "w").write(VTT)
            return ""

        with mock.patch.object(yt, "_run", fake_run):
            info = yt.read_video("jNQXAC9IVRw")
        self.assertEqual(info["title"], "T")
        self.assertEqual(info["lang"], "en")
        self.assertIn("Delimitation & seats", info["transcript"])
        self.assertEqual(len(calls), 2)

    def test_no_captions_still_returns_metadata(self):
        def fake_run(argv, cwd=None, timeout=0):
            if "--dump-json" in argv:
                return '{"title":"T","channel":"C"}\n'
            raise yt.TranscriptError("no subtitles")
        with mock.patch.object(yt, "_run", fake_run):
            info = yt.read_video("jNQXAC9IVRw")
        self.assertEqual(info["transcript"], "")

    def test_errors_are_scrubbed(self):
        class P:
            returncode = 1
            stdout = ""
            stderr = "boom https://u:pw@host/x?token=abc123"
        with mock.patch("subprocess.run", return_value=P()):
            with self.assertRaises(yt.TranscriptError) as cm:
                yt._run(["x"])
        self.assertNotIn("abc123", str(cm.exception))
        self.assertNotIn(":pw@", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
