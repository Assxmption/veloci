# Review of `Panniantong/Agent-Reach` (v1.6.1, commit 8d9ecc1) and what VELOCI took from it

Read-only static review (the code was cloned and read, never installed or run).
Coverage: all 126 tracked files; an AST sweep of all 53 Python files for process, deletion,
network, permission, environment, dynamic-import and native-code calls; a scan of every text
file for hidden/invisible characters, HTML comments and prompt-injection phrases (none found);
the CI workflows; the shell scripts; and a line-by-line read of the install, download,
browser, session, config and platform-channel code. Per-site parsers (e.g. `xueqiu.py`) were
checked through the sweep, not read line by line. This is a thorough static review, not a
guarantee; the third-party packages it installs were NOT audited.

## Clean
- No `eval`/`exec`/`pickle`/obfuscated payloads; subprocess calls use argument lists.
- No analytics / phone-home hosts. Network targets are the platforms, GitHub, nodejs.org,
  astral.sh, r.jina.ai and mcp.exa.ai (page reads/search), and Groq/OpenAI (transcription,
  user's own key).
- Files are written privately (0600, atomic, no symlink following); config is parsed with
  `yaml.safe_load`; every delete is limited to paths recorded in the tool's own ledger.
- CI uses only official GitHub actions (version tags, not commit SHAs).
- Correction to an earlier summary: a `browser_cookie3` stub only stops *one* tool
  (`bili-cli`) reading browser cookies. The toolkit's own session-reuse code DOES copy a
  site's login cookies out of a connected Chrome through the extension (see below).

## Not adopted (risk)
| Item | Why not |
|---|---|
| `cloakbrowser` (stealth Chromium) | Unreviewed third-party binary built to evade detection |
| `opencli` npm daemon + Chrome extension downloaded from "latest" with no hash | Runs in a browser holding logged-in sessions, with remote debugging enabled |
| `boss-agent-cli` from a personal GitHub zip | Pinned to a commit but no content hash, unrelated to our needs |
| `uv` installed via a downloaded `install.sh` | Equivalent to `curl | sh` |
| Instagram / X / Reddit via a logged-in browser | Account-ban risk (X already restricted the throwaway account) and cookie copying |
| Jina reader (`r.jina.ai`) as default | Every page read is sent to a third party (the public-URL guard runs first, so internal addresses are not) |
| Session reuse (`session_reuse.py`) | Copies site-scoped login cookies from the user's connected Chrome into its own browser |
| Keys in `~/.agent-reach/config.yaml` | Plaintext (0600). We keep keys in `.env` / the environment instead |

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
