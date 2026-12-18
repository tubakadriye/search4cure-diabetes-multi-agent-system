from __future__ import annotations

import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException, Request
from sqlalchemy import select

from app.config import SESSION_COOKIE_NAME, SESSION_TTL_HOURS
from app.db.models import AuthSession, User
from app.db.session import get_db


@dataclass(frozen=True)
class Principal:
    user_id: uuid.UUID
    email: str
    is_admin: bool
    session_id: uuid.UUID
    csrf_token: str


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_session(user: User) -> tuple[str, str, datetime]:
    raw_token = secrets.token_urlsafe(48)
    csrf_token = secrets.token_urlsafe(32)
    expires_at = datetime.now(timezone.utc) + timedelta(hours=SESSION_TTL_HOURS)
    with get_db() as db:
        db.add(AuthSession(user_id=user.id, token_hash=_token_hash(raw_token),
                           csrf_token=csrf_token, expires_at=expires_at))
    return raw_token, csrf_token, expires_at


def resolve_principal(request: Request) -> Principal:
    raw_token = request.cookies.get(SESSION_COOKIE_NAME)
    if not raw_token or len(raw_token) > 256:
        raise HTTPException(status_code=401, detail="Authentication required")
    with get_db() as db:
        session = db.scalar(
            select(AuthSession).where(AuthSession.token_hash == _token_hash(raw_token))
        )
        if not session or session.revoked_at is not None or session.expires_at <= datetime.now(timezone.utc):
            raise HTTPException(status_code=401, detail="Authentication required")
        user = db.get(User, session.user_id)
        if not user or not user.is_active:
            raise HTTPException(status_code=401, detail="Authentication required")
        return Principal(user_id=user.id, email=user.email, is_admin=user.is_admin,
                         session_id=session.id, csrf_token=session.csrf_token)


def require_principal(request: Request) -> Principal:
    principal = resolve_principal(request)
    request.state.principal = principal
    return principal


from app.security.origin import origin_tuple

def require_csrf(request: Request, principal: Principal) -> None:
    supplied = request.headers.get("x-csrf-token", "")
    if not supplied or not secrets.compare_digest(supplied, principal.csrf_token):
        raise HTTPException(status_code=403, detail="CSRF validation failed")
    origin = request.headers.get("origin")
    if not origin:
        raise HTTPException(status_code=403, detail="Origin header required")
    # Same-origin only. Origin headers must be bare origins with no path, credentials or query.
    expected = request.app.state.public_origin or f"{request.url.scheme}://{request.headers.get('host', '')}"
    if origin_tuple(origin) is None or origin_tuple(origin) != origin_tuple(expected):
        raise HTTPException(status_code=403, detail="Cross-origin request rejected")
    fetch_site = request.headers.get("sec-fetch-site")
    if fetch_site == "cross-site":
        raise HTTPException(status_code=403, detail="Cross-site request rejected")


def revoke_session(principal: Principal) -> None:
    with get_db() as db:
        session = db.get(AuthSession, principal.session_id)
        if session:
            session.revoked_at = datetime.now(timezone.utc)
