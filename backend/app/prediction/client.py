"""Bridge to a locally-run prediction service.

A proxy rather than letting the browser call the model directly, for the same
three reasons the old backend had this shape:

  * the page is served from this backend's origin and the model would run on
    another, so a direct call is cross-origin and needs CORS on a service that
    has no authentication of its own;
  * the model service should bind to loopback and stay unreachable from the
    network -- only this backend needs to talk to it;
  * the session check every other endpoint uses guards this one too.

No model is wired in yet. `PREDICTION_SERVICE_URL` names whatever service is
running -- point it at one and this starts working with no other change. Until
then, "the model service is not running" is a normal, expected state that the
panel shows plainly, never a fabricated prediction.
"""
from __future__ import annotations

from typing import Any

import httpx

from ..errors import AppError

# A service that is not running should fail fast, not make every poll wait.
# The read timeout is generous: the first call after a service starts can pay
# for a model load, which for a deep model can take several seconds.
TIMEOUT = httpx.Timeout(30.0, connect=3.0)


class PredictionClient:
    def __init__(self, http: httpx.AsyncClient, base_url: str):
        self._http = http
        self._base = base_url.rstrip("/")

    @property
    def base_url(self) -> str:
        return self._base

    async def health(self) -> dict[str, Any]:
        """Never raises: reachability is a fact to report, not a backend failure."""
        try:
            response = await self._http.get(f"{self._base}/health", timeout=TIMEOUT)
        except httpx.HTTPError as error:
            return {"available": False,
                    "detail": f"Not reachable at {self._base} ({type(error).__name__}). Start your prediction "
                              "service and point PREDICTION_SERVICE_URL at it if it isn't at the default."}
        if response.status_code != 200:
            return {"available": False, "detail": f"Unhealthy: HTTP {response.status_code}."}
        try:
            body = response.json()
        except ValueError:
            body = None
        return {"available": True, "detail": body if isinstance(body, dict) else {}}

    async def symbols(self) -> list[str] | None:
        """The stocks the model covers, or None when the service cannot say (not running, older service)."""
        try:
            response = await self._http.get(f"{self._base}/symbols", timeout=TIMEOUT)
            body = response.json() if response.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None
        found = body.get("symbols") if isinstance(body, dict) else None
        return [str(s) for s in found] if isinstance(found, list) else None

    async def predict(self, symbol: str, timeframe: str, as_of: str | None, period: str = "short") -> dict[str, Any]:
        params: dict[str, str] = {"symbol": symbol, "timeframe": timeframe, "period": period}
        if as_of:
            params["asOf"] = as_of
        out = await self._get("/predict", params)
        out.pop("embedding", None)   # for a future decision layer, not the browser
        return out

    async def pnl(self) -> dict[str, Any]:
        """The live paper account that trades the 5-minute intraday decisions."""
        return await self._get("/pnl", {})

    async def _get(self, path: str, params: dict[str, str]) -> dict[str, Any]:
        try:
            response = await self._http.get(f"{self._base}{path}", params=params, timeout=TIMEOUT)
        except httpx.HTTPError as error:
            raise AppError(503, f"Prediction service unreachable at {self._base} ({type(error).__name__}). "
                                "Start it and point PREDICTION_SERVICE_URL at it if it isn't at the default.",
                           code="prediction_service_unreachable") from None

        try:
            body = response.json()
        except ValueError:
            raise AppError(502, "Unreadable response from the prediction service.",
                           code="prediction_bad_response") from None

        if response.status_code != 200:
            # The model's own reason ("not enough bars", "no trained model for this timeframe") is far
            # more useful than a generic failure, and is passed through unchanged, at its own status.
            detail = body.get("error") if isinstance(body, dict) else None
            code = body.get("reason") if isinstance(body, dict) else None
            raise AppError(response.status_code, detail or f"Prediction service error (HTTP {response.status_code}).",
                           code=code if isinstance(code, str) else None)

        if not isinstance(body, dict):
            raise AppError(502, "Unreadable response from the prediction service.", code="prediction_bad_response")

        return dict(body)
