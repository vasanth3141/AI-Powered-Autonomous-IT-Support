"""Pydantic schemas for JWT authentication and RBAC."""

from typing import Literal

from pydantic import BaseModel, Field

RoleName = Literal["viewer", "analyst", "approver"]


class LoginRequest(BaseModel):
    """Credentials payload for POST /api/v1/auth/login."""

    username: str = Field(..., min_length=1, max_length=100)
    password: str = Field(..., min_length=1, max_length=200)


class TokenResponse(BaseModel):
    """JWT access token response."""

    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    username: str
    role: RoleName


class UserIdentity(BaseModel):
    """Authenticated caller identity extracted from a validated JWT."""

    username: str
    role: RoleName
