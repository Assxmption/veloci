"""Redact secrets from text before it is logged, printed or saved."""

from __future__ import annotations

import re

_URL_USERINFO = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]{0,19}://)[^/\s@]+@")
_BARE_USERINFO = re.compile(r"(?<![A-Za-z0-9._%+\-])[^:/\s@]+:[^/\s@]+@(?=[A-Za-z0-9.\-\[])")
_QUERY_SECRET = re.compile(
    r"([?&#](?:access[_-]?token|auth[_-]?token|token|bearer|api[_-]?key|key|password|"
    r"passwd|secret|signature|sig|session(?:id)?|cookie|credential)=)[^&#\s]*",
    re.IGNORECASE,
)
# Token shapes this project handles.
_BEARER = re.compile(r"(?i)\b(bearer|token)\s+[A-Za-z0-9._\-]{12,}")
_APIFY = re.compile(r"\bapify_api_[A-Za-z0-9]{8,}")
_GOOGLE_KEY = re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}")
_COOKIE_PAIR = re.compile(r"(?i)\b(auth_token|ct0|sessionid|csrftoken|reddit_session)\s*=\s*[^;\s\"']+")
_ENV_SECRET = re.compile(
    r"(?im)^(\s*(?:[A-Z0-9_]*(?:TOKEN|SECRET|KEY|COOKIES|PASSWORD))\s*=\s*).+$"
)


def scrub_secrets(text: object) -> str:
    """Return str(text) with URL credentials, token-shaped strings and cookies masked."""
    s = str(text)
    s = _URL_USERINFO.sub(r"\1***@", s)
    s = _BARE_USERINFO.sub("***@", s)
    s = _QUERY_SECRET.sub(r"\1***", s)
    s = _BEARER.sub(lambda m: f"{m.group(1)} ***", s)
    s = _APIFY.sub("apify_api_***", s)
    s = _GOOGLE_KEY.sub("AIza***", s)
    s = _COOKIE_PAIR.sub(lambda m: f"{m.group(1)}=***", s)
    s = _ENV_SECRET.sub(r"\1***", s)
    return s
