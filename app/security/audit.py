from __future__ import annotations

import hashlib
import hmac
from app.config import AUDIT_HASH_KEY
from app.db.models import AuditEvent


def record_audit(db, principal, action: str, resource_type: str | None = None,
                 resource_id: str | None = None, outcome: str = "success", request=None) -> None:
    """Store security-relevant metadata only; never persist prompts, patient rows or secrets here."""
    source_hash = None
    request_id = None
    if request is not None:
        request_id = request.headers.get("x-request-id", "")[:64] or None
        client_ip = request.client.host if request.client else ""
        if client_ip and AUDIT_HASH_KEY:
            source_hash = hmac.new(AUDIT_HASH_KEY.encode("utf-8"), client_ip.encode("utf-8"), hashlib.sha256).hexdigest()
    db.add(AuditEvent(
        actor_user_id=getattr(principal, "user_id", None), action=action[:80],
        resource_type=(resource_type or "")[:80] or None,
        resource_id=(str(resource_id)[:128] if resource_id else None),
        outcome=outcome[:24], request_id=request_id, source_ip_hash=source_hash,
    ))
