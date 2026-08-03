# Branch A: GAF-CNN tactical classifier

This service converts a completed window of one-minute closing prices into two
Gramian Angular Field channels (GASF and GADF) and predicts `DOWN`,
`NO_TRADE`, or `UP` for a future horizon.

It is intentionally separate from the Spring Boot service: Java owns market
data ingestion and WebSocket delivery; Python owns ML training and inference.

## Safety rules implemented here

- inputs must be strictly time ordered and contain only completed candles;
- each GAF image is normalised from its own lookback window only;
- labels use a close strictly after the input window;
- the training split is chronological, never random.

## Local setup

Use Python 3.12 (not the currently installed Python 3.14):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
```

## Training

The CSV must contain at least `timestamp` and `close`; `timestamp` must be
sortable from oldest to newest. `close` is the completed one-minute candle
close.

```powershell
python -m app.training --csv data\RELIANCE_1m.csv --symbol RELIANCE --output artifacts\branch_a_v1.pt
```

The default task uses 60 candles to classify the signed 15-minute forward
return. Moves smaller than `0.001` (10 bps) are `NO_TRADE`; tune that only
after including your actual costs and slippage.

## Inference API

```powershell
$env:BRANCH_A_MODEL_PATH = "artifacts\branch_a_v1.pt"
uvicorn app.service:app --host 127.0.0.1 --port 8001
```

`POST /predict` accepts a symbol and 60 completed candles:

```json
{
  "symbol": "RELIANCE",
  "candles": [{"timestamp": "2026-07-24T09:15:00Z", "close": 2950.0}]
}
```

The Spring Boot service should call this endpoint only after a 1-minute candle
has closed, then broadcast the returned prediction through its WebSocket.
