# Review of `Panniantong/Agent-Reach` (v1.6.1, commit 8d9ecc1) and what VELOCI took from it

Read-only static review (the code was cloned and read, never installed or run). All 126
tracked files were pattern-scanned; the install, download, browser and platform-channel
code was read line by line. Site-specific files (e.g. `xueqiu.py`, `cli.py`) were not read
in full, so this is a solid review, not a guarantee.

## Clean
- No `eval`/`exec`/`pickle`/obfuscated payloads; subprocess calls use argument lists.
- No analytics / phone-home hosts. Network targets are the platforms, GitHub, nodejs.org,
  astral.sh, r.jina.ai and mcp.exa.ai (page reads/search), and Groq/OpenAI (transcription,
  user's own key).
- A `browser_cookie3` stub stops tools reading the user's own browser cookies; files are
  written privately.

## Not adopted (risk)
| Item | Why not |
|---|---|
| `cloakbrowser` (stealth Chromium) | Unreviewed third-party binary built to evade detection |
| `opencli` npm daemon + Chrome extension downloaded from "latest" with no hash | Runs in a browser holding logged-in sessions, with remote debugging enabled |
| `boss-agent-cli` from a personal GitHub zip | Pinned to a commit but no content hash, unrelated to our needs |
| `uv` installed via a downloaded `install.sh` | Equivalent to `curl | sh` |
| Instagram / X / Reddit via a logged-in browser | Account-ban risk (X already restricted the throwaway account) and cookie copying |
| Jina reader (`r.jina.ai`) as default | Shares every URL read with a third party |

## Adopted (re-written, not copied) — see `safety/` and `scrapers/youtube_transcript.py`
- `safety/urls.py` — public-URL validation (IP literals incl. legacy spellings, localhost,
  metadata hosts, userinfo, look-alike hosts) and DNS check that every answer is public.
- `safety/secrets.py` — masks URL credentials, query secrets, bearer tokens, Apify/Google
  keys, X cookies and `*_TOKEN/*_KEY/*_SECRET` env lines before logging/printing.
- `safety/files.py` — atomic 0600 writes that refuse symlinks.
- `safety/fetch.py` — direct (no proxy service) public-page text reader: every redirect hop
  re-validated, 2 MB cap, text content types only, scripts/styles stripped.
- `scrapers/youtube_transcript.py` — subtitles/metadata through pinned `yt-dlp`, no browser,
  login, cookies or API key; strict target validation; no shell; scrubbed environment
  (none of our API keys reach the child process); `--ignore-config --no-plugin-dirs
  --no-cookies-from-browser`.

## Pinned dependency
`yt-dlp==2026.12.6`, no extras (the `default` extra also installs a JavaScript challenge
solver, left out on purpose). Reviewed wheel: pure Python, no `.pth` auto-run files.
sha256 `68889fa4cd4a5fc89487cd0c53bb7e33ec1ec8213df249604a6a6bb7adde1992`.
Trade-off: without that extra some YouTube videos may not resolve; transcripts that do work
are unaffected. Upgrade by re-reviewing the new wheel, not blindly.

## Known residual risks
- `resolve_public_addresses` is check-then-connect: a DNS-rebinding race is theoretically
  possible. Timeouts, size caps and redirect re-validation limit it.
- yt-dlp itself is third-party code that talks to YouTube; it is pinned, run unprivileged
  without our secrets, but its internals were not audited.
