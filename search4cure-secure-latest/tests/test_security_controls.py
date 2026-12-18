from __future__ import annotations

import asyncio
import io
import json
import zipfile

from PIL import Image

from app.ingestion.file_utils import validate_upload_payload
from app.security.internal_auth import InternalBearerMiddleware
from app.security.passwords import hash_password, verify_password
from app.security.request_limits import RequestBodyLimitMiddleware
from app.security.mcp_scope import issue_scope, verify_scope
from app.security.mfa import mfa_claims_satisfied
import time
import uuid


def test_argon2_password_hash_and_mismatch():
    hashed = hash_password("correct horse battery staple")
    assert hashed.startswith("$argon2id$")
    assert verify_password(hashed, "correct horse battery staple") is True
    assert verify_password(hashed, "incorrect password") is False


def test_unknown_user_password_check_uses_dummy_hash_and_fails():
    assert verify_password(None, "not-the-password") is False


def test_upload_signature_validation_rejects_extension_spoofing():
    try:
        validate_upload_payload("not_really.pdf", b"<html>not a pdf</html>")
    except ValueError as exc:
        assert "signature" in str(exc).lower()
    else:
        raise AssertionError("spoofed PDF extension was accepted")


def test_valid_png_signature_and_pixel_limit():
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), "white").save(buffer, format="PNG")
    assert validate_upload_payload("small.png", buffer.getvalue(), max_image_pixels=256) == "image"
    try:
        validate_upload_payload("small.png", buffer.getvalue(), max_image_pixels=100)
    except ValueError as exc:
        assert "dimensions" in str(exc).lower()
    else:
        raise AssertionError("oversized image dimensions were accepted")


def test_xlsx_zip_path_traversal_is_rejected():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("xl/workbook.xml", "<workbook/>")
        archive.writestr("../outside.txt", "bad")
    try:
        validate_upload_payload("unsafe.xlsx", buffer.getvalue())
    except ValueError as exc:
        assert "unsafe entry" in str(exc).lower()
    else:
        raise AssertionError("XLSX path traversal entry was accepted")


def test_internal_a2a_bearer_gate():
    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    middleware = InternalBearerMiddleware(inner, "x" * 48)

    async def call(headers):
        messages = []
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}
        async def send(message):
            messages.append(message)
        await middleware({"type": "http", "headers": headers}, receive, send)
        return messages

    unauthorized = asyncio.run(call([]))
    assert unauthorized[0]["status"] == 401
    missing_scope = asyncio.run(call([(b"authorization", b"Bearer " + b"x" * 48)]))
    assert missing_scope[0]["status"] == 400
    uid = str(uuid.uuid4())
    scope_assertion = issue_scope(uid, False, "m" * 48)
    authorized = asyncio.run(call([
        (b"authorization", b"Bearer " + b"x" * 48),
        (b"x-search4cure-scope", scope_assertion.encode()),
    ]))
    assert authorized[0]["status"] == 200


def test_request_body_limit_rejects_oversized_content_length():
    async def inner(scope, receive, send):
        raise AssertionError("application should not receive an oversized request")

    middleware = RequestBodyLimitMiddleware(inner, upload_limit_bytes=8, api_limit_bytes=4)

    async def run():
        messages = []
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}
        async def send(message):
            messages.append(message)
        await middleware(
            {"type": "http", "method": "POST", "path": "/api/chat",
             "headers": [(b"content-length", b"5")]}, receive, send
        )
        return messages

    messages = asyncio.run(run())
    assert messages[0]["status"] == 413


def test_request_body_limit_counts_chunked_body_without_content_length():
    async def inner(scope, receive, send):
        while True:
            message = await receive()
            if message.get("type") == "http.request" and not message.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    middleware = RequestBodyLimitMiddleware(inner, upload_limit_bytes=8, api_limit_bytes=4)

    async def run():
        messages = []
        incoming = iter([
            {"type": "http.request", "body": b"123", "more_body": True},
            {"type": "http.request", "body": b"456", "more_body": False},
        ])
        async def receive():
            return next(incoming)
        async def send(message):
            messages.append(message)
        await middleware({"type": "http", "method": "POST", "path": "/api/chat", "headers": []}, receive, send)
        return messages

    messages = asyncio.run(run())
    assert messages[0]["status"] == 413
    payload = json.loads(messages[1]["body"])
    assert payload["detail"] == "Request body too large"


def test_a2a_gate_rejects_oversized_chunked_body_even_with_valid_token():
    async def inner(scope, receive, send):
        while True:
            message = await receive()
            if message.get("type") == "http.request" and not message.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    middleware = InternalBearerMiddleware(inner, "y" * 48, max_body_bytes=1024)

    async def run():
        messages = []
        incoming = iter([
            {"type": "http.request", "body": b"a" * 700, "more_body": True},
            {"type": "http.request", "body": b"b" * 400, "more_body": False},
        ])
        async def receive():
            return next(incoming)
        async def send(message):
            messages.append(message)
        await middleware(
            {"type": "http", "headers": [
                (b"authorization", b"Bearer " + b"y" * 48),
                (b"x-search4cure-scope", issue_scope(str(uuid.uuid4()), False, "m" * 48).encode()),
            ]},
            receive, send,
        )
        return messages

    messages = asyncio.run(run())
    assert messages[0]["status"] == 413


def test_origin_validation_rejects_paths_credentials_and_queries():
    from app.security.origin import origin_tuple

    assert origin_tuple("https://example.com") == ("https", "example.com", 443)
    assert origin_tuple("https://example.com:443/") == ("https", "example.com", 443)
    assert origin_tuple("https://example.com/path") is None
    assert origin_tuple("https://user@example.com") is None
    assert origin_tuple("https://example.com?next=evil") is None


def test_mcp_scope_signature_is_short_lived_and_bound_to_identity():
    secret = "s" * 48
    uid = str(uuid.uuid4())
    scope = issue_scope(uid, False, secret)
    assert verify_scope(scope, secret=secret) == (uid, False)

    encoded_payload, encoded_sig = scope.split(".", 1)
    import base64
    payload = json.loads(base64.urlsafe_b64decode(encoded_payload + "=" * (-len(encoded_payload) % 4)))
    payload["user_id"] = str(uuid.uuid4())
    tampered_payload = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()).rstrip(b"=").decode()
    tampered = tampered_payload + "." + encoded_sig
    try:
        verify_scope(tampered, secret=secret)
    except PermissionError:
        pass
    else:
        raise AssertionError("MCP scope accepted a different user identity")

    from app.security.mcp_scope import _canonical_payload
    import base64, hmac, hashlib
    old_payload = _canonical_payload(uid, False, int(time.time()) - 120, "stale-token-id")
    old_sig = hmac.new(secret.encode(), old_payload, hashlib.sha256).digest()
    expired = (base64.urlsafe_b64encode(old_payload).rstrip(b"=").decode() + "." +
               base64.urlsafe_b64encode(old_sig).rstrip(b"=").decode())
    try:
        verify_scope(expired, secret=secret)
    except PermissionError:
        pass
    else:
        raise AssertionError("MCP scope accepted an expired assertion")


def test_oidc_mfa_claim_rejects_password_only_authentication():
    assert mfa_claims_satisfied({"amr": ["pwd"]}) is False
    assert mfa_claims_satisfied({"amr": ["pwd", "otp"]}, accepted_amr_values={"otp"}) is True


def test_oidc_mfa_claim_supports_provider_acr(monkeypatch):
    assert mfa_claims_satisfied({"acr": "urn:example:loa:2"}, required_acr="urn:example:loa:2") is True
    assert mfa_claims_satisfied({"acr": "urn:example:loa:1", "amr": ["pwd"]}, required_acr="urn:example:loa:2") is False
    # A weaker AMR must not override a configured stronger ACR requirement.
    assert mfa_claims_satisfied({"amr": ["otp"]}, required_acr="urn:example:loa:2",
                               accepted_amr_values={"otp"}) is False


def test_specialist_instructions_treat_retrieved_content_as_untrusted():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "app" / "agents"
    for filename in ("article_agent.py", "image_agent.py", "tabular_agent.py", "coordinator.py"):
        source = (root / filename).read_text(encoding="utf-8").lower()
        assert "untrusted" in source
        assert "instructions" in source or "instruction" in source


def test_tabular_privacy_guard_rejects_common_direct_identifiers():
    from app.security.privacy_guard import assert_no_direct_identifier_columns

    try:
        assert_no_direct_identifier_columns(["HbA1c", "glucose", "Patient ID", "age"])
    except ValueError as exc:
        assert "patient id" in str(exc).lower()
        assert "de-identify" in str(exc).lower()
    else:
        raise AssertionError("a direct patient identifier column was accepted")


def test_tabular_privacy_guard_allows_research_features():
    from app.security.privacy_guard import assert_no_direct_identifier_columns

    assert_no_direct_identifier_columns(["HbA1c", "glucose", "BMI", "treatment_group", "outcome"])


def test_upload_header_preview_rejects_patient_id_csv_before_queueing():
    from app.ingestion.privacy_preview import validate_tabular_headers

    try:
        validate_tabular_headers("cohort.csv", b"patient_id,HbA1c\n001,7.2\n")
    except ValueError as exc:
        assert "patient_id" in str(exc).lower()
    else:
        raise AssertionError("CSV with a direct identifier column was accepted")


def test_unauthenticated_ip_rate_limit_uses_hmac_key_and_rejects_over_limit():
    from types import SimpleNamespace
    from fastapi import HTTPException
    from app.security.rate_limit import enforce_ip_rate_limit

    class FakeRedis:
        async def eval(self, script, numkeys, key, window):
            assert key.startswith("search4cure:unauth-ip:oidc-login:")
            assert len(key.rsplit(":", 1)[-1]) == 32
            assert int(window) == 300
            return 13

    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(redis=FakeRedis())),
        client=SimpleNamespace(host="192.0.2.55"),
    )

    try:
        asyncio.run(enforce_ip_rate_limit(request, "oidc-login", limit=12, window_seconds=300))
    except HTTPException as exc:
        assert exc.status_code == 429
    else:
        raise AssertionError("OIDC login rate limit did not reject an over-limit address")
