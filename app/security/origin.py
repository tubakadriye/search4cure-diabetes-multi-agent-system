from __future__ import annotations

from urllib.parse import urlsplit


def origin_tuple(value: str) -> tuple[str, str, int] | None:
    """Parse a strict HTTP Origin value, rejecting non-origin URL components."""
    try:
        parts = urlsplit(value)
        if (
            parts.scheme.lower() not in {"http", "https"}
            or not parts.hostname
            or parts.username
            or parts.password
            or parts.path not in {"", "/"}
            or parts.query
            or parts.fragment
        ):
            return None
        port = parts.port
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    host = parts.hostname.lower()
    default_port = 443 if scheme == "https" else 80
    return scheme, host, port or default_port
