---
name: veloci-trends
description: Detect and report live trends for a niche with VELOCI — run the engines (Reddit, YouTube, Google Trends, X, news, Instagram), show the trending reels/posts/videos behind each trend, diagnose a failing engine, and safely read one YouTube transcript or public web page. Use when asked what is trending, to run or debug a scraper/engine, to check Apify/Instagram, or to read a video/page. Never logs in for the user and never installs third-party browser-driving scrapers.
---

# VELOCI trend detection

Live data only: an engine returns real items or reports why it could not. There is no
synthetic or fallback data. If an engine shows `failed`, say so; do not paper over it.

## Run it

```bash
python main.py --health                       # per-engine OK/FAIL (no model download needed)
python main.py --show --niche delimitation_bill   # one live cycle + trending reels/posts report
python main.py --instagram-check --niche delimitation_bill   # Apify token, usage, ~$0.03 test
python main.py --transcript <youtube-url-or-id>   # title, channel, views, subtitle text
python main.py --read-url https://example.com/a   # one PUBLIC page as plain text
```

Niches: `tech_ai`, `finance`, `entertainment`, `delimitation_bill` (see `config.py`).
`--show` writes `output/trending_<niche>_<time>.md` and `.json`. Read the **Engines this
cycle** section first: it says which engines ran, failed, or found nothing, and why.

## Reading results
- A trend needs several agreeing signals; "no trend met the bar" is a real result.
- Instagram reels and posts are scraped in equal numbers and listed with equal weight.
  Reels returned by Instagram hashtags are mostly 2–9 days old; rank is by weighted
  interactions per hour, so a fast new reel beats a bigger old one.
- Velocity comes from real post times. Undated items never count toward velocity.

## Keys (never ask the user to paste them in chat)
Keys live in `.env` (git-ignored): `REDDIT_CLIENT_ID/SECRET`, `YOUTUBE_API_KEY`,
`APIFY_TOKEN`, `X_COOKIES`, optional `NEWS_API_KEY`, `EMBEDDING_MODEL`. If a key is
missing the engine reports `failed`; tell the user which variable to set. In a cloud
session use the secure credential form for header-style keys; cookies cannot go through
it. Treat any secret pasted in chat as exposed and tell the user to rotate it.

## Cost and account safety
- Instagram uses Apify and costs money: a full refresh is up to ~120 results (~$0.28).
  Prefer `--instagram-check` before a full run; respect the monthly budget guard.
- X scraping uses a throwaway account's cookies and breaks X's terms. Never use the
  user's real account; stop at the first block (401/403/429/"locked").

## Hard rules
1. Never log in for the user, ask for passwords, or print/echo cookies or keys.
2. Never install or run third-party scraping toolkits, stealth browsers, browser
   extensions, or `curl | sh` installers. Review such repos read-only first
   (see `docs/SECURITY_REVIEW_agent_reach.md`).
3. Only fetch public http(s) pages; private, local and metadata addresses are refused
   by `safety/`. Do not send URLs to third-party reader proxies.
4. Pin and review any new dependency (exact version, inspect the wheel); no extras that
   pull in code execution.
5. Never commit `.env`, caches (`.instagram_cache.json`), or the SQLite database.

## Troubleshooting
| Symptom | Likely cause | Action |
|---|---|---|
| Reddit `FAIL`, JSON 403 | No Reddit app credentials | Set `REDDIT_CLIENT_ID/SECRET` |
| YouTube `FAIL` | No `YOUTUBE_API_KEY` | Set it in `.env` |
| X `FAIL` | No/blocked cookies | New throwaway account; run less often |
| Instagram `FAIL` | No/invalid token or no credit | Run `--instagram-check`, read its message |
| News `FAIL` | Feeds/GDELT blocked or rate-limited | Retry later; check network |
| Clustering crash on import | `torch`/`transformers` mismatch | Fresh venv, `pip install -r requirements.txt` |

Code map: `scrapers/` (one file per engine), `pipeline/` (aggregator, NLP, ranker,
report), `safety/` (URL/secret/file helpers), `main.py` (CLI), tests in `tests/`.
