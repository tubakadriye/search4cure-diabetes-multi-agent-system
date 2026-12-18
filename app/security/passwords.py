from __future__ import annotations

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError, VerifyMismatchError

_password_hasher = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=2, hash_len=32, salt_len=16)
# Valid Argon2id hash used for a dummy verification to reduce account-enumeration timing differences.
_DUMMY_HASH = "$argon2id$v=19$m=65536,t=3,p=2$gagLPYScdAEVEfnC9t4b9A$O/RK0HkwCbuTq0ek+StfMa6SUegyTglP1qthyXHzqqw"


def hash_password(password: str) -> str:
    if len(password) < 14:
        raise ValueError("Password must contain at least 14 characters")
    if len(password) > 1024:
        raise ValueError("Password is too long")
    return _password_hasher.hash(password)


def verify_password(password_hash: str | None, password: str) -> bool:
    candidate = password_hash or _DUMMY_HASH
    try:
        verified = _password_hasher.verify(candidate, password)
        return bool(password_hash and verified)
    except (VerifyMismatchError, VerificationError, ValueError):
        return False
