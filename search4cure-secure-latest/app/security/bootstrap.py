from __future__ import annotations

import os
from sqlalchemy import select
from app.db.models import User
from app.db.session import get_db
from app.security.passwords import hash_password


def bootstrap_admin() -> None:
    email = os.getenv("BOOTSTRAP_ADMIN_EMAIL", "").strip().lower()
    password = os.getenv("BOOTSTRAP_ADMIN_PASSWORD", "")
    if not email and not password:
        if os.getenv("APP_ENV", "development").lower() == "production":
            raise RuntimeError("Set BOOTSTRAP_ADMIN_EMAIL and BOOTSTRAP_ADMIN_PASSWORD before production startup")
        return
    if not email or not password or len(password) < 14:
        raise RuntimeError("BOOTSTRAP_ADMIN_EMAIL and a BOOTSTRAP_ADMIN_PASSWORD of at least 14 characters are required")
    with get_db() as db:
        existing = db.scalar(select(User).where(User.email == email))
        if existing:
            # Deliberately do not reset the password on restart.
            return
        any_user = db.scalar(select(User).limit(1))
        if any_user:
            raise RuntimeError("This deployment already has an administrator. Use the explicit admin rotation command.")
        db.add(User(email=email, password_hash=hash_password(password), is_active=True, is_admin=True))
