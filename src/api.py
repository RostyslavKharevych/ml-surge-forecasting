"""Read-only Contract 3 endpoints over the committed artifacts, loaded once at startup
(backend-preparation rows 7, 8, 9, 11). Run: uvicorn src.api:app --reload"""

from datetime import date

import pandas as pd
from fastapi import FastAPI, HTTPException

from src.config import DATA_DIR
from src.features.modeling import BUCKETS

ARTIFACTS = DATA_DIR / "artifacts"
BUCKET_FIELDS = {"mins_since_end": "mins_since_end", "time_bin": "time_bin", "y_baseline": "baseline",
                 "y_actual": "actual", "y_total_pred": "predicted", "surge_delta_actual": "surge_actual",
                 "surge_delta_pred": "surge_predicted"}

EVENTS = pd.read_parquet(ARTIFACTS / "events_2025.parquet")
PREDICTIONS = pd.read_parquet(ARTIFACTS / "predictions_2025.parquet")

app = FastAPI(title="Surge Regressor API")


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
    return records(curve[list(BUCKET_FIELDS)].rename(columns=BUCKET_FIELDS))
