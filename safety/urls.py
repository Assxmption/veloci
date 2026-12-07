"""URL validation for untrusted input (SSRF and look-alike-host defence)."""

from __future__ import annotations

import ipaddress
import socket
from typing import List
from urllib.parse import urlsplit

_BLOCKED_HOSTS = {
    "home.arpa", "instance-data", "internal", "ip6-localhost", "ip6-loopback",
    "lan", "local", "localdomain", "localhost", "metadata.google.internal",
}
_BLOCKED_SUFFIXES = (".home.arpa", ".internal", ".lan", ".local", ".localdomain", ".localhost")


class UnsafeURL(ValueError):
    """The URL is not a clearly public http(s) address."""


def _literal_ip(host: str):
    """Parse canonical and legacy IPv4 spellings (e.g. 2130706433, 0x7f.1) without DNS."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except OSError:
        return None


def normalize_public_http_url(url: str) -> str:
    """Return a normalised http(s) URL or raise UnsafeURL. Never touches the network."""
    candidate = str(url or "").strip()
    if (
        not candidate
        or "\\" in candidate
        or any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in candidate)
    ):
        raise UnsafeURL("only public HTTP(S) URLs are allowed")
    if "://" not in candidate:
        candidate = f"https://{candidate}"
    try:
        parts = urlsplit(candidate)
        host = (parts.hostname or "").lower().rstrip(".")
        _ = parts.port  # raises on malformed / out-of-range ports
    except (TypeError, ValueError):
        raise UnsafeURL("only public HTTP(S) URLs are allowed") from None

    ip = _literal_ip(host)
    if (
        parts.scheme.lower() not in {"http", "https"}
        or not host
        or parts.username is not None
        or parts.password is not None
        or "%" in host
        or host in _BLOCKED_HOSTS
        or host.endswith(_BLOCKED_SUFFIXES)
        or ("." not in host and ip is None)
        or (ip is not None and not ip.is_global)
    ):
        raise UnsafeURL("only public HTTP(S) URLs are allowed")
    return parts.geturl()


def host_matches(url: str, *domains: str) -> bool:
    """True if the URL's real host equals, or is a subdomain of, one of `domains`.

    Uses the parsed hostname, so `x.com.evil.test` and `x.com@evil.test` do NOT match.
    """
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower().rstrip(".")
        _ = parts.port
    except (TypeError, ValueError):
        return False
    if parts.scheme.lower() not in {"http", "https"} or not host:
        return False
    if parts.username is not None or parts.password is not None:
        return False
    for d in domains:
        d = d.lower().strip(".")
        if host == d or host.endswith("." + d):
            return True
    return False


def resolve_public_addresses(host: str, port: int = 443) -> List[str]:
    """DNS-resolve `host` and require EVERY answer to be a public address.

    Blocks hostnames that point at private/loopback/link-local space. (A
    DNS-rebinding race between this check and the connection is a known residual
    risk of check-then-connect; callers keep timeouts and size limits tight.)
    """
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as e:
        raise UnsafeURL(f"could not resolve {host}: {e}") from None
    addrs = sorted({i[4][0] for i in infos})
    if not addrs:
        raise UnsafeURL(f"{host} did not resolve")
    for a in addrs:
        if not ipaddress.ip_address(a.split("%")[0]).is_global:
            raise UnsafeURL(f"{host} resolves to a non-public address")
    return addrs
