"""Contract 3 endpoints over the committed artifacts, loaded once at startup
(backend-preparation rows 5, 7-11, 14). Run: uvicorn src.api:app --reload"""

from datetime import date
import json
import os

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from src.config import ARTIFACTS_DIR
from src.features.modeling import BUCKETS
from src.models import simulate

BUCKET_FIELDS = {
    "mins_since_end": "mins_since_end",
    "time_bin": "time_bin",
    "y_baseline": "baseline",
    "y_actual": "actual",
    "y_total_pred": "predicted",
    "surge_delta_actual": "surge_actual",
    "surge_delta_pred": "surge_predicted",
    "fare_baseline": "fare_baseline",
    "fare_actual": "fare_actual",
    "fare_total_pred": "fare_predicted",
    "pay_baseline": "pay_baseline",
    "pay_actual": "pay_actual",
    "pay_total_pred": "pay_predicted",
}

EVENTS = pd.read_parquet(ARTIFACTS_DIR / "events_2025.parquet")
PREDICTIONS = pd.read_parquet(ARTIFACTS_DIR / "predictions_2025.parquet")
SIMULATE_ARTIFACTS = simulate.load_artifacts()
EVALUATION_SUMMARY = json.loads((ARTIFACTS_DIR / "evaluation_summary.json").read_text())

app = FastAPI(title="Surge Regressor API")

def parse_cors_origins(raw: str | None) -> list[str]:
    cleaned = (raw or "").strip()
    if not cleaned or cleaned == "*":
        return ["*"]
    return [origin.strip() for origin in cleaned.split(",") if origin.strip()]


CORS_ALLOW_ORIGINS = parse_cors_origins(os.environ.get("CORS_ALLOW_ORIGINS", "*"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class Scenario(BaseModel):
    """Contract 3 /simulate inputs, matching simulate.simulate(); the rules live in src/models/simulate.py.
    Strict, so true/"17000" are not coerced past simulate.py's checks and typos are not ignored."""
    model_config = ConfigDict(strict=True, extra="forbid")

    venue_zone_id: int
    event_type: str
    estimated_event_end: str
    attendance: int | None = None
    rain: bool | None = None


@app.exception_handler(simulate.ScenarioError)
def scenario_error(request: Request, error: simulate.ScenarioError):
    return JSONResponse(status_code=422, content={"detail": str(error)})


def records(frame):
    """JSON-ready rows: missing values become None, naive Timestamps serialise as ISO strings."""
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


@app.get("/events")
def list_events(venue_zone_id: int | None = None, event_type: str | None = None,
                date_from: date | None = None, date_to: date | None = None):
    day = EVENTS.event_start.dt.date
    keep = pd.Series(True, index=EVENTS.index)
    if venue_zone_id is not None:
        keep &= EVENTS.venue_zone_id == venue_zone_id
    if event_type is not None:
        keep &= EVENTS.event_type == event_type
    if date_from is not None:
        keep &= day >= date_from
    if date_to is not None:
        keep &= day <= date_to
    return records(EVENTS[keep])


@app.get("/demands/{event_id}")
def event_demands(event_id: str):
    if not (EVENTS.event_id == event_id).any():
        raise HTTPException(404, f"unknown event_id {event_id!r}")
    curve = (PREDICTIONS[PREDICTIONS.event_id == event_id]
             .set_index("mins_since_end").loc[list(BUCKETS)].reset_index())
    for col in BUCKET_FIELDS:
        if col not in curve.columns:
            curve[col] = None
    return records(curve[list(BUCKET_FIELDS)].rename(columns=BUCKET_FIELDS))


@app.post("/simulate")
def simulate_scenario(scenario: Scenario):
    return simulate.simulate(SIMULATE_ARTIFACTS, **scenario.model_dump())


@app.get("/simulate/options")
def simulate_options():
    return {"event_types": simulate.EVENT_TYPES}


@app.get("/metrics")
def model_metrics():
    return EVALUATION_SUMMARY
