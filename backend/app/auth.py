"""Firebase Auth single-user allowlist middleware with DEV_AUTH_BYPASS toggle."""
from __future__ import annotations

import base64
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Optional

from fastapi import Depends, HTTPException, Request, status

from .config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UserContext:
    uid: str
    email: str
    dev_bypass: bool = False


def _parse_service_account_json(raw: str) -> dict[str, Any]:
    """Parse raw JSON or base64-encoded Firebase service account credentials."""
    text = raw.strip()
    if not text.startswith("{"):
        text = base64.b64decode(text).decode("utf-8")
    data = json.loads(text)
    if not isinstance(data, dict) or "private_key" not in data:
        raise ValueError("Invalid Firebase service account JSON payload.")
    return data


def ensure_firebase_app(settings: Settings):
    """Lazily initialize the default firebase_admin app (supports inline JSON, key file, ADC, or emulator)."""
    import firebase_admin
    from firebase_admin import credentials

    try:
        return firebase_admin.get_app()
    except ValueError:
        pass

    options: dict[str, Any] = {}
    if settings.firebase_project_id:
        options["projectId"] = settings.firebase_project_id

    raw_json = settings.firebase_service_account_json or os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "")
    if raw_json and raw_json.strip():
        info = _parse_service_account_json(raw_json)
        if not options.get("projectId") and info.get("project_id"):
            options["projectId"] = info["project_id"]
        cred = credentials.Certificate(info)
        return firebase_admin.initialize_app(cred, options or None)

    cred_path = settings.google_application_credentials or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")
    if cred_path and os.path.exists(cred_path):
        cred = credentials.Certificate(cred_path)
        return firebase_admin.initialize_app(cred, options or None)

    return firebase_admin.initialize_app(options=options or None)


def verify_firebase_id_token(token: str, settings: Settings) -> dict[str, Any]:
    """Verify a Firebase ID token via firebase-admin. Separated for easy test mocking."""
    ensure_firebase_app(settings)
    from firebase_admin import auth as fb_auth

    return fb_auth.verify_id_token(token)


TokenVerifier = Callable[[str, Settings], dict[str, Any]]


def build_auth_dependency(
    settings_provider: Callable[[], Settings] = get_settings,
    verifier: TokenVerifier = verify_firebase_id_token,
):
    async def _require_user(request: Request) -> UserContext:
        settings = settings_provider()

        if settings.dev_auth_bypass:
            return UserContext(
                uid="dev-local-user",
                email=settings.allowed_user_email or "dev@local.test",
                dev_bypass=True,
            )

        allowed_email = (settings.allowed_user_email or "").strip().lower()
        if not allowed_email:
            logger.error("DEV_AUTH_BYPASS is false but ALLOWED_USER_EMAIL is not configured.")
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Server misconfiguration: ALLOWED_USER_EMAIL is not set.",
            )

        auth_header: Optional[str] = request.headers.get("Authorization")
        if not auth_header or not auth_header.startswith("Bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing Bearer Firebase ID token.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        raw_token = auth_header[7:].strip()
        if not raw_token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Empty Bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        try:
            decoded = verifier(raw_token, settings)
        except Exception as exc:
            logger.warning("Firebase token verification failed: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired Firebase ID token.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

        email = (decoded.get("email") or "").strip().lower()
        if not email or email != allowed_email:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Account is not on the single-user allowlist.",
            )

        return UserContext(
            uid=str(decoded.get("uid") or decoded.get("sub") or email),
            email=email,
            dev_bypass=False,
        )

    return _require_user


require_user = build_auth_dependency()
CurrentUser = Depends(require_user)
