from __future__ import annotations

import base64
import hashlib
import json
import secrets
from urllib.parse import urlencode

import httpx
import jwt
from fastapi import HTTPException, Request
from fastapi.responses import RedirectResponse
from sqlalchemy import select
from starlette.concurrency import run_in_threadpool

from app.config import (
    OIDC_ISSUER, OIDC_CLIENT_ID, OIDC_CLIENT_SECRET, OIDC_REDIRECT_URI,
    OIDC_ALLOWED_EMAILS, OIDC_REQUIRE_MFA, OIDC_REQUIRED_ACR, OIDC_MFA_AMR_VALUES,
)
from app.db.models import User
from app.db.session import get_db
from app.security.passwords import hash_password
from app.security.sessions import create_session
from app.security.mfa import mfa_claims_satisfied as _mfa_claims_satisfied

STATE_TTL_SECONDS = 300


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


async def _discovery() -> dict:
    url = f"{OIDC_ISSUER}/.well-known/openid-configuration"
    async with httpx.AsyncClient(timeout=httpx.Timeout(10, connect=3), follow_redirects=False,
                                 trust_env=False) as client:
        response = await client.get(url, headers={"Accept": "application/json"})
        response.raise_for_status()
        metadata = response.json()
    if metadata.get("issuer", "").rstrip("/") != OIDC_ISSUER:
        raise HTTPException(503, "Configured identity provider metadata is invalid")
    for field in ("authorization_endpoint", "token_endpoint", "jwks_uri"):
        if not str(metadata.get(field, "")).startswith("https://"):
            raise HTTPException(503, "Identity provider endpoints must use HTTPS")
    return metadata


async def begin_oidc_login(request: Request) -> RedirectResponse:
    redis = getattr(request.app.state, "redis", None)
    if redis is None:
        raise HTTPException(503, "Authentication service unavailable")
    metadata = await _discovery()
    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    verifier = _b64url(secrets.token_bytes(48))
    challenge = _b64url(hashlib.sha256(verifier.encode("ascii")).digest())
    state_doc = json.dumps({"nonce": nonce, "verifier": verifier}, separators=(",", ":"))
    await redis.setex(f"search4cure:oidc-state:{state}", STATE_TTL_SECONDS, state_doc)
    params = {
        "response_type": "code", "client_id": OIDC_CLIENT_ID,
        "redirect_uri": OIDC_REDIRECT_URI, "scope": "openid email profile",
        "state": state, "nonce": nonce,
        "code_challenge": challenge, "code_challenge_method": "S256",
    }
    return RedirectResponse(f"{metadata['authorization_endpoint']}?{urlencode(params)}", status_code=302)


def _verify_id_token(id_token: str, jwks_uri: str, expected_nonce: str) -> dict:
    jwks = jwt.PyJWKClient(jwks_uri, cache_jwk_set=True, lifespan=300, timeout=5)
    signing_key = jwks.get_signing_key_from_jwt(id_token)
    claims = jwt.decode(
        id_token, signing_key.key,
        algorithms=["RS256", "RS384", "RS512", "ES256", "ES384"],
        audience=OIDC_CLIENT_ID, issuer=OIDC_ISSUER,
        options={"require": ["iss", "sub", "aud", "exp", "iat", "nonce"]},
        leeway=60,
    )
    if not secrets.compare_digest(str(claims.get("nonce", "")), expected_nonce):
        raise ValueError("OIDC nonce validation failed")
    audiences = claims.get("aud")
    if isinstance(audiences, list) and len(audiences) > 1 and claims.get("azp") != OIDC_CLIENT_ID:
        raise ValueError("OIDC authorized party validation failed")
    return claims


async def finish_oidc_login(request: Request, code: str | None, state: str | None):
    redis = getattr(request.app.state, "redis", None)
    if redis is None or not code or not state or len(state) > 200 or len(code) > 4096:
        raise HTTPException(400, "Invalid identity provider response")
    key = f"search4cure:oidc-state:{state}"
    # Consume state atomically so replayed callbacks cannot reuse the PKCE verifier.
    state_doc = await redis.eval(
        "local v=redis.call('GET', KEYS[1]); if v then redis.call('DEL', KEYS[1]); end; return v",
        1, key,
    )
    if not state_doc:
        raise HTTPException(400, "Login state expired or already used")
    flow = json.loads(state_doc)
    metadata = await _discovery()
    async with httpx.AsyncClient(timeout=httpx.Timeout(15, connect=4), follow_redirects=False,
                                 trust_env=False) as client:
        token_response = await client.post(
            metadata["token_endpoint"],
            data={
                "grant_type": "authorization_code", "code": code,
                "redirect_uri": OIDC_REDIRECT_URI, "client_id": OIDC_CLIENT_ID,
                "client_secret": OIDC_CLIENT_SECRET,
                "code_verifier": flow["verifier"],
            },
            headers={"Accept": "application/json"},
        )
        if token_response.status_code != 200:
            raise HTTPException(401, "Identity provider authentication failed")
        token_data = token_response.json()
    id_token = token_data.get("id_token")
    if not isinstance(id_token, str) or len(id_token) > 20000:
        raise HTTPException(401, "Identity provider did not return a valid ID token")
    try:
        claims = await run_in_threadpool(_verify_id_token, id_token, metadata["jwks_uri"], flow["nonce"])
    except Exception:
        raise HTTPException(401, "Identity token validation failed") from None

    email = str(claims.get("email", "")).strip().lower()
    if claims.get("email_verified") is not True or email not in OIDC_ALLOWED_EMAILS:
        raise HTTPException(403, "This identity is not allowed to access Search4Cure")
    if OIDC_REQUIRE_MFA and not _mfa_claims_satisfied(
        claims, required_acr=OIDC_REQUIRED_ACR, accepted_amr_values=OIDC_MFA_AMR_VALUES
    ):
        raise HTTPException(403, "The identity provider did not confirm the required MFA level")

    with get_db() as db:
        user = db.scalar(select(User).where(User.email == email))
        if user is None:
            # Only allowlisted, verified OIDC identities are provisioned. They are never admins by default.
            user = User(email=email, password_hash=hash_password(secrets.token_urlsafe(48)),
                        is_active=True, is_admin=False)
            db.add(user)
            db.flush()
        if not user.is_active:
            raise HTTPException(403, "This account is disabled")
        token, csrf_token, _expires = create_session(user)
        from app.security.audit import record_audit
        with get_db(user_id=user.id, is_admin=user.is_admin) as audit_db:
            record_audit(audit_db, type("PrincipalView", (), {"user_id": user.id})(),
                         "auth.oidc_login", outcome="success", request=request)
    response = RedirectResponse("/", status_code=303)
    from app.config import SESSION_COOKIE_NAME, COOKIE_SECURE, SESSION_TTL_HOURS
    response.set_cookie(key=SESSION_COOKIE_NAME, value=token, httponly=True, secure=COOKIE_SECURE,
                        samesite="strict", max_age=SESSION_TTL_HOURS * 3600, path="/")
    response.headers["Cache-Control"] = "no-store"
    return response
