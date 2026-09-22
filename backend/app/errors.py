"""One error shape for the whole API: {"message": ..., "status": ...}.

The UI shows `message` verbatim, and several screens depend on it being the
precise, actionable text ("set X") rather than a bare status line. FastAPI's
default {"detail": ...} would hide that behind a different key, so every error
path -- our own, HTTPException, and request validation -- is normalised here.
"""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


class AppError(Exception):
    """`code` is an optional machine-readable reason for the UI to branch on
    (e.g. "broker_token_rejected"), kept apart from the human `message`."""

    def __init__(self, status: int, message: str, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code


def _body(status: int, message: str, code: str | None = None) -> JSONResponse:
    body = {"message": message, "status": status}
    if code:
        body["code"] = code
    return JSONResponse(body, status_code=status)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_: Request, error: AppError):
        return _body(error.status, error.message, error.code)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, error: StarletteHTTPException):
        return _body(error.status_code, str(error.detail))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, error: RequestValidationError):
        first = error.errors()[0] if error.errors() else {}
        where = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
        text = first.get("msg", "Invalid request")
        return _body(422, f"{where}: {text}" if where else text)
