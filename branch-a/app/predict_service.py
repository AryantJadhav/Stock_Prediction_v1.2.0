"""Minimal HTTP service exposing Branch A predictions to the Java backend.

Standard library only -- no FastAPI, no Flask. This service does one thing, and
adding a web framework to a project that does not otherwise have one is a
dependency the deployment has to carry forever for no benefit here.

Bound to 127.0.0.1 by default: the model is reached only by the local backend,
never from the network. There is no authentication, and binding publicly would
expose an unauthenticated endpoint.

    python -m app.predict_service --port 8100 --experiment branch_a_axisbank_full
"""

from __future__ import annotations

import argparse
import json
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .phase1_predict import NotEnoughData, load_model, predict

CONFIG: dict = {"experiment": "branch_a_axisbank_full", "artifacts": None}


class Handler(BaseHTTPRequestHandler):

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = {key: values[0] for key, values in parse_qs(parsed.query).items()}

        if parsed.path == "/health":
            self._send(200, {"status": "ok", "experiment": CONFIG["experiment"]})
            return

        if parsed.path == "/predict":
            symbol = query.get("symbol")
            if not symbol:
                self._send(400, {"error": "symbol is required"})
                return
            try:
                result = predict(
                    symbol=symbol,
                    timeframe=query.get("timeframe", "15m"),
                    experiment=query.get("experiment", CONFIG["experiment"]),
                    as_of=query.get("asOf"),
                    artifacts=CONFIG["artifacts"],
                )
                self._send(200, result)
            except NotEnoughData as error:
                # 422, not 500: the request was well-formed, the data simply is
                # not sufficient. The caller should show this, not retry it.
                self._send(422, {"error": str(error), "reason": "insufficient_data"})
            except FileNotFoundError as error:
                self._send(404, {"error": str(error), "reason": "model_missing"})
            except Exception as error:  # noqa: BLE001
                traceback.print_exc()
                self._send(500, {"error": f"{type(error).__name__}: {error}"})
            return

        self._send(404, {"error": f"no route {parsed.path}"})

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        # One compact line per request instead of the default's noise.
        print(f"  {self.address_string()} {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--experiment", default="branch_a_axisbank_full")
    parser.add_argument("--artifacts", type=Path, default=None)
    parser.add_argument("--warm", default="15m",
                        help="Comma-separated timeframes to load at startup")
    args = parser.parse_args()

    CONFIG["experiment"] = args.experiment
    CONFIG["artifacts"] = args.artifacts

    # Load models before accepting requests. A Keras load takes seconds; paying
    # that on the first request makes the first prediction of the day look like
    # a hang, and under a scheduler it may miss its bar entirely.
    for timeframe in [item.strip() for item in args.warm.split(",") if item.strip()]:
        try:
            load_model(args.experiment, timeframe, args.artifacts)
            print(f"  loaded {args.experiment}/{timeframe}")
        except Exception as error:  # noqa: BLE001
            print(f"  could not load {timeframe}: {error}")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"\nBranch A prediction service on http://{args.host}:{args.port}")
    print("  GET /health")
    print("  GET /predict?symbol=AXISBANK&timeframe=15m\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
