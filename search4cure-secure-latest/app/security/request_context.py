from __future__ import annotations

from contextvars import ContextVar, Token
import uuid

_scope: ContextVar[tuple[uuid.UUID, bool] | None] = ContextVar("search4cure_request_scope", default=None)
_scope_assertion: ContextVar[str | None] = ContextVar("search4cure_mcp_scope_assertion", default=None)


def set_scope(user_id: str | uuid.UUID, is_admin: bool) -> Token:
    try:
        uid = uuid.UUID(str(user_id))
    except ValueError as exc:
        raise ValueError("Invalid user scope") from exc
    return _scope.set((uid, bool(is_admin)))


def reset_scope(token: Token) -> None:
    _scope.reset(token)


def get_scope() -> tuple[uuid.UUID, bool]:
    value = _scope.get()
    if value is None:
        raise PermissionError("No authenticated Search4Cure request scope is active")
    return value


def set_scope_assertion(assertion: str) -> Token:
    if not isinstance(assertion, str) or not 20 <= len(assertion) <= 2048:
        raise PermissionError("A valid signed user-scope assertion is required")
    return _scope_assertion.set(assertion)


def reset_scope_assertion(token: Token) -> None:
    _scope_assertion.reset(token)


def get_scope_assertion() -> str:
    value = _scope_assertion.get()
    if value is None:
        raise PermissionError("No signed user-scope assertion is active")
    return value
