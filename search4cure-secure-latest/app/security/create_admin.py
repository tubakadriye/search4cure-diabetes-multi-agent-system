"""Rotate the existing single administrator password and revoke all sessions.

Usage: BOOTSTRAP_ADMIN_EMAIL=... BOOTSTRAP_ADMIN_PASSWORD=... python -m app.security.create_admin
This utility deliberately cannot create a second administrator.
"""
from __future__ import annotations

import os
import re

from sqlalchemy import select

from app.db.models import AuthSession, User
from app.db.session import get_db, init_db
from app.security.passwords import hash_password


def main() -> None:
    email = os.environ.get("BOOTSTRAP_ADMIN_EMAIL", "").strip().lower()
    password = os.environ.get("BOOTSTRAP_ADMIN_PASSWORD", "")
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise SystemExit("Set BOOTSTRAP_ADMIN_EMAIL to the existing administrator's valid email")
    if len(password) < 14 or len(password) > 1024:
        raise SystemExit("BOOTSTRAP_ADMIN_PASSWORD must contain 14 to 1024 characters")

    init_db()
    with get_db() as db:
        user = db.scalar(select(User).where(User.email == email))
        if user is None or not user.is_admin:
            raise SystemExit("Administrator account not found; this command only rotates an existing admin")
        db.query(AuthSession).filter(AuthSession.user_id == user.id).delete(synchronize_session=False)
        user.password_hash = hash_password(password)
        user.is_active = True
        user.is_admin = True
    print("Administrator password updated; all existing sessions were revoked.")


if __name__ == "__main__":
    main()
