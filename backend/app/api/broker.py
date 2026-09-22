"""Broker credential endpoints (per-user, backed by Supabase).

Not carried over from the old backend: GET /api/broker/secret, which returned the
decrypted secret key to the browser so the form could prefill it. A key capable
of placing trades has no business round-tripping through the UI; the form shows
"secret saved" and a blank field means "keep the stored one", which the old page
already supported.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from ..auth.deps import current_user
from ..errors import AppError

router = APIRouter(prefix="/api/broker", tags=["broker"])


class _Body(BaseModel):
    model_config = ConfigDict(populate_by_name=True)


class SaveCredentials(_Body):
    api_key: str = Field(alias="apiKey")
    secret_key: str | None = Field(default=None, alias="secretKey")
    customer_id: str | None = Field(default=None, alias="customerId")


class SaveCustomerId(_Body):
    customer_id: str = Field(alias="customerId")


class SaveAccessToken(_Body):
    access_token: str = Field(alias="accessToken")


class SaveSecondary(_Body):
    api_key: str = Field(alias="apiKey")
    secret_key: str | None = Field(default=None, alias="secretKey")


def _need(value: str | None, name: str) -> str:
    if value is None or not value.strip():
        raise AppError(400, f"{name} is required")
    return value


def _store(request: Request):
    return request.app.state.credentials


@router.get("/storage-status")
async def storage_status(request: Request):
    """Whether cloud storage is usable, so the UI can explain rather than fail on save."""
    return _store(request).storage_status()


@router.get("/credentials")
async def get_credentials(request: Request, user: str = Depends(current_user)):
    return await _store(request).summary(user)


@router.post("/credentials")
async def save_credentials(body: SaveCredentials, request: Request, user: str = Depends(current_user)):
    _need(body.api_key, "apiKey")
    return await _store(request).save(user, body.api_key, body.secret_key, body.customer_id)


@router.post("/access-token")
async def save_access_token(body: SaveAccessToken, request: Request, user: str = Depends(current_user)):
    _need(body.access_token, "accessToken")
    await _store(request).save_access_token(user, body.access_token)
    return await _store(request).summary(user)


@router.post("/customer-id")
async def save_customer_id(body: SaveCustomerId, request: Request, user: str = Depends(current_user)):
    _need(body.customer_id, "customerId")
    return await _store(request).save_customer_id(user, body.customer_id)


@router.post("/secondary")
async def save_secondary(body: SaveSecondary, request: Request, user: str = Depends(current_user)):
    _need(body.api_key, "apiKey")
    return await _store(request).save_secondary(user, body.api_key, body.secret_key)


@router.delete("/credentials")
async def delete_credentials(request: Request, user: str = Depends(current_user)):
    await _store(request).delete(user)
    return {"deleted": True}
