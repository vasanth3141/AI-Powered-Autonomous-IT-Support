"""JWT authentication, bcrypt password verification, and role-based access control (RBAC)."""

import logging
import os
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Annotated

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.schemas.auth import RoleName, UserIdentity
from config.settings import Settings, get_settings

logger = logging.getLogger("audit.auth")
_bearer_scheme = HTTPBearer(auto_error=False)


def _hash_password(plain: str) -> bytes:
    return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt(rounds=4))


def _verify_password(plain: str, hashed: bytes) -> bool:
    return bcrypt.checkpw(plain.encode("utf-8"), hashed)


@lru_cache(maxsize=4)
def _cached_hashes(
    dev_pw: str, viewer_pw: str | None, analyst_pw: str | None, approver_pw: str | None
) -> dict[str, tuple[RoleName, bytes]]:
    return {
        "viewer": ("viewer", _hash_password(viewer_pw or dev_pw)),
        "analyst": ("analyst", _hash_password(analyst_pw or dev_pw)),
        "approver": ("approver", _hash_password(approver_pw or dev_pw)),
    }


def _build_user_store(settings: Settings | None = None) -> dict[str, tuple[RoleName, bytes]]:
    cfg = settings or get_settings()
    dev_pw = os.getenv("AUTH_DEV_PASSWORD") or cfg.auth_dev_password
    return _cached_hashes(
        dev_pw,
        os.getenv("AUTH_VIEWER_PASSWORD") or cfg.auth_viewer_password,
        os.getenv("AUTH_ANALYST_PASSWORD") or cfg.auth_analyst_password,
        os.getenv("AUTH_APPROVER_PASSWORD") or cfg.auth_approver_password,
    )


def authenticate_user(
    username: str, password: str, settings: Settings | None = None
) -> UserIdentity | None:
    """Verify username and password; return UserIdentity or None."""
    users = _build_user_store(settings)
    record = users.get(username.strip())
    if record is None:
        logger.warning("auth_login outcome=failure reason=unknown_user username=%s", username)
        return None
    role, pw_hash = record
    if not _verify_password(password, pw_hash):
        logger.warning("auth_login outcome=failure reason=bad_password username=%s", username)
        return None
    logger.info("auth_login outcome=success username=%s role=%s", username, role)
    return UserIdentity(username=username.strip(), role=role)


def create_access_token(user: UserIdentity, settings: Settings | None = None) -> str:
    """Issue a signed HS256 JWT containing sub and role claims."""
    cfg = settings or get_settings()
    now = datetime.now(UTC)
    payload = {
        "sub": user.username,
        "role": user.role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=cfg.jwt_expire_minutes)).timestamp()),
    }
    return jwt.encode(payload, cfg.jwt_secret_key, algorithm=cfg.jwt_algorithm)


def decode_access_token(token: str, settings: Settings | None = None) -> UserIdentity:
    """Decode and validate a JWT access token."""
    cfg = settings or get_settings()
    try:
        payload = jwt.decode(
            token,
            cfg.jwt_secret_key,
            algorithms=[cfg.jwt_algorithm],
            options={"require": ["sub", "role", "exp"]},
        )
        return UserIdentity(username=str(payload["sub"]), role=payload["role"])
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token has expired.",
        ) from exc
    except (jwt.InvalidTokenError, ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
        ) from exc


def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> UserIdentity:
    """FastAPI dependency requiring a valid Bearer JWT."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer authentication token.",
        )
    return decode_access_token(credentials.credentials, settings=settings)


def require_role(*allowed_roles: RoleName) -> Callable[[UserIdentity], UserIdentity]:
    """Return a dependency enforcing that the caller holds one of allowed_roles."""

    def _role_guard(user: Annotated[UserIdentity, Depends(get_current_user)]) -> UserIdentity:
        if user.role not in allowed_roles:
            logger.warning(
                "auth_rbac_denied username=%s role=%s required=%s",
                user.username,
                user.role,
                ",".join(allowed_roles),
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role}' is not permitted for this operation.",
            )
        return user

    return _role_guard
