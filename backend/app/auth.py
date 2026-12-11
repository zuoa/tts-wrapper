from __future__ import annotations

import secrets
from fastapi import Header, HTTPException, Request, status


async def verify_api_key(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> None:
    """Optional Bearer / X-API-Key authentication.

    Disabled when TTS_API_KEYS is empty. Enabled automatically when one or more
    keys are configured via environment variable.
    """
    settings = request.app.state.settings
    valid_keys: list[str] = settings.api_key_list
    if not valid_keys:
        return

    token: str | None = None
    if authorization:
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1].strip()
    if not token and x_api_key:
        token = x_api_key.strip()

    if not token or not any(secrets.compare_digest(token, k) for k in valid_keys):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error": {
                    "message": "Invalid or missing API key. Provide 'Authorization: Bearer <API_KEY>'.",
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }
            },
            headers={"WWW-Authenticate": "Bearer"},
        )
