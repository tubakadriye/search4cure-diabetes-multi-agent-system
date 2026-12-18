from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
import uuid


def _canonical_payload(user_id: str, is_admin: bool, issued_at: int, nonce: str) -> bytes:
    body = {
        "v": 1,
        "user_id": str(uuid.UUID(str(user_id))),
        "is_admin": bool(is_admin),
        "iat": int(issued_at),
        "jti": nonce,
    }
    return json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")


def issue_scope(user_id: str, is_admin: bool, secret: str) -> str:
    """Create a short-lived tenant assertion in the trusted Coordinator process.

    The signing secret is shared only by the web/Coordinator and the relevant MCP
    server. A2A specialist processes forward the opaque token; they cannot mint
    an assertion for another user.
    """
    if len(secret) < 32:
        raise ValueError("MCP scope signing secret is too short")
    issued_at = int(time.time())
    payload = _canonical_payload(user_id, is_admin, issued_at, secrets.token_urlsafe(16))
    signature = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).digest()
    return f"{base64.urlsafe_b64encode(payload).rstrip(b'=').decode('ascii')}.{base64.urlsafe_b64encode(signature).rstrip(b'=').decode('ascii')}"


def verify_scope(scope_token: str, secret: str, max_age_seconds: int = 90) -> tuple[str, bool]:
    if len(secret) < 32 or not isinstance(scope_token, str) or len(scope_token) > 2048:
        raise PermissionError("Invalid MCP caller scope")
    try:
        encoded_payload, encoded_signature = scope_token.split(".", 1)
        payload = base64.urlsafe_b64decode(encoded_payload + "=" * (-len(encoded_payload) % 4))
        signature = base64.urlsafe_b64decode(encoded_signature + "=" * (-len(encoded_signature) % 4))
        decoded = json.loads(payload)
        if set(decoded) != {"v", "user_id", "is_admin", "iat", "jti"} or decoded["v"] != 1:
            raise ValueError("Invalid scope payload")
        uid = str(uuid.UUID(decoded["user_id"]))
        issued_at = decoded["iat"]
        is_admin = decoded["is_admin"]
        if type(issued_at) is not int or type(is_admin) is not bool or not isinstance(decoded["jti"], str):
            raise ValueError("Invalid scope claim types")
        if abs(int(time.time()) - issued_at) > max_age_seconds:
            raise PermissionError("Expired MCP caller scope")
        expected_payload = _canonical_payload(uid, is_admin, issued_at, decoded["jti"])
        expected_signature = hmac.new(secret.encode("utf-8"), expected_payload, hashlib.sha256).digest()
        if not hmac.compare_digest(expected_signature, signature):
            raise PermissionError("Invalid MCP caller signature")
        return uid, is_admin
    except PermissionError:
        raise
    except Exception as exc:
        raise PermissionError("Invalid MCP caller scope") from exc
