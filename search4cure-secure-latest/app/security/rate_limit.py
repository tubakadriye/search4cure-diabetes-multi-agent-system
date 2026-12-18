from __future__ import annotations

import hashlib
import hmac
import re
try:
    from redis.asyncio import Redis
except ImportError:  # Redis is required at runtime; keep unit tests/import-time checks usable without it.
    from typing import Any as Redis
from fastapi import HTTPException, Request
from app.config import AUDIT_HASH_KEY

_RATE_LIMIT_SCRIPT = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then redis.call('EXPIRE', KEYS[1], ARGV[1]) end
return current
"""


async def enforce_login_rate_limit(request: Request, email: str) -> None:
    redis: Redis | None = getattr(request.app.state, "redis", None)
    if redis is None:
        raise HTTPException(status_code=503, detail="Authentication service unavailable")
    address = request.client.host if request.client else "unknown"
    identity = hashlib.sha256(email.strip().lower().encode()).hexdigest()[:24]
    ip_hash = hashlib.sha256(address.encode()).hexdigest()[:24]
    # Per-email counters are independent of source IP, so distributed attempts
    # cannot bypass the account-specific threshold by rotating addresses.
    key = f"search4cure:login-email:{identity}"
    ip_key = f"search4cure:login-ip:{ip_hash}"
    try:
        count = await redis.eval(_RATE_LIMIT_SCRIPT, 1, key, 300)
        ip_count = await redis.eval(_RATE_LIMIT_SCRIPT, 1, ip_key, 300)
    except Exception:
        # Fail closed: do not accept a login while throttling is unavailable.
        raise HTTPException(status_code=503, detail="Authentication service unavailable") from None
    if int(count) > 5 or int(ip_count) > 25:
        raise HTTPException(status_code=429, detail="Too many login attempts. Try again later.")


async def clear_login_rate_limit(request: Request, email: str) -> None:
    redis: Redis | None = getattr(request.app.state, "redis", None)
    if redis is None:
        return
    address = request.client.host if request.client else "unknown"
    identity = hashlib.sha256(email.strip().lower().encode()).hexdigest()[:24]
    ip_hash = hashlib.sha256(address.encode()).hexdigest()[:24]
    # Keep the per-IP bucket so rotating email addresses cannot bypass throttling.
    try:
        await redis.delete(f"search4cure:login-email:{identity}")
    except Exception:
        # Clearing a successful attempt is an optimization, not an auth dependency.
        return


async def enforce_api_rate_limit(request: Request, principal, scope: str, limit: int, window_seconds: int) -> None:
    redis: Redis | None = getattr(request.app.state, "redis", None)
    if redis is None:
        raise HTTPException(status_code=503, detail="Request protection service unavailable")
    key = f"search4cure:api:{scope}:{principal.user_id}:{principal.session_id}"
    try:
        count = await redis.eval(_RATE_LIMIT_SCRIPT, 1, key, window_seconds)
    except Exception:
        raise HTTPException(status_code=503, detail="Request protection service unavailable") from None
    if int(count) > limit:
        raise HTTPException(status_code=429, detail="Request rate limit exceeded. Try again later.")


async def enforce_ip_rate_limit(request: Request, scope: str, limit: int, window_seconds: int) -> None:
    """Rate-limit unauthenticated routes (OIDC start/callback) by source address.

    The source address is HMACed before becoming part of a Redis key. When a
    production HMAC key is configured, Redis does not store raw client IPs.
    """
    redis: Redis | None = getattr(request.app.state, "redis", None)
    if redis is None:
        raise HTTPException(status_code=503, detail="Request protection service unavailable")
    if not re.fullmatch(r"[a-z0-9-]{1,40}", scope) or limit < 1 or window_seconds < 1:
        raise ValueError("Invalid rate-limit policy")
    address = request.client.host if request.client else "unknown"
    key_secret = (AUDIT_HASH_KEY or "search4cure-development-rate-key").encode("utf-8")
    address_digest = hmac.new(key_secret, address.encode("utf-8"), hashlib.sha256).hexdigest()[:32]
    key = f"search4cure:unauth-ip:{scope}:{address_digest}"
    try:
        count = await redis.eval(_RATE_LIMIT_SCRIPT, 1, key, window_seconds)
    except Exception:
        # Authentication endpoints fail closed if the throttling store is unavailable.
        raise HTTPException(status_code=503, detail="Request protection service unavailable") from None
    if int(count) > limit:
        raise HTTPException(status_code=429, detail="Too many authentication requests. Try again later.")
