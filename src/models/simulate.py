"""/simulate scenario → 8-bucket demand curve, no HTTP (backend-preparation rows 2–6, 12, 14)."""

import json

import pandas as pd

from src.config import ARTIFACTS_DIR, VENUE_CONFIG
from src.features.baseline import prediction_buckets
from src.features.modeling import WEEKEND_DAYS
from src.models.inference import load_bundle, predict_event_curve

BARCLAYS, CITI_FIELD = (VENUE_CONFIG[venue]["core_zone"] for venue in ("barclays", "citi_field"))
EVENT_TYPES = {BARCLAYS: ("basketball", "concert", "family_show", "circus", "comedy"),
               CITI_FIELD: ("baseball", "concert")}
RAIN_MM = {"none": 0.0, "light": 0.5, "heavy": 3.7}
CAPACITY = {BARCLAYS: 19_000, CITI_FIELD: 42_000}
TEMP_BOUNDS = (0.0, 105.0)
TRAINING_TEMP_RANGE = (12.6, 92.1)
LOW_DATA_PAIRS = {(CITI_FIELD, "concert")}
SCHOOL_HOLIDAYS_KNOWN_UNTIL = 2025  # last year of the NYC school list in src/processing/events.py
BUCKET_FIELDS = {"mins_since_end": "mins_since_end", "time_bin": "time_bin", "y_baseline": "baseline",
                 "y_total_pred": "predicted", "surge_delta_pred": "surge_predicted"}


class ScenarioError(ValueError):
    """An invalid scenario input; the API returns it as 422."""


def load_artifacts(folder=ARTIFACTS_DIR):
    """Model bundle, typical baseline and temp_f defaults, loaded once by the caller."""
    return {"bundle": load_bundle(folder / "model.joblib"),
            "baseline": pd.read_parquet(folder / "typical_baseline.parquet"),
            "defaults": json.loads((folder / "simulate_defaults.json").read_text())}


def parse_end(value):
    try:
        end = pd.Timestamp(value)
    except (ValueError, TypeError):
        raise ScenarioError(f"estimated_event_end {value!r} is not a date and time") from None
    if pd.isna(end) or end.tzinfo is not None:
        raise ScenarioError("estimated_event_end must be a naive America/New_York date and time")
    return end


def validate_scenario(venue_zone_id, event_type, attendance, rain, temp_f):
    allowed = EVENT_TYPES.get(venue_zone_id)
    if allowed is None or event_type not in allowed:
        raise ScenarioError(f"event_type {event_type!r} is not allowed at venue {venue_zone_id!r}; "
                            f"allowed: {allowed or EVENT_TYPES}")
    if attendance is not None and (not isinstance(attendance, int) or isinstance(attendance, bool)
                                   or not 1 <= attendance <= CAPACITY[venue_zone_id]):
        raise ScenarioError(f"attendance must be an integer from 1 to {CAPACITY[venue_zone_id]}")
    if rain not in RAIN_MM:
        raise ScenarioError(f"rain must be one of {list(RAIN_MM)}")
    if temp_f is not None and (not isinstance(temp_f, (int, float)) or isinstance(temp_f, bool)
                               or not TEMP_BOUNDS[0] <= temp_f <= TEMP_BOUNDS[1]):
        raise ScenarioError(f"temp_f must be from {TEMP_BOUNDS[0]} to {TEMP_BOUNDS[1]} °F")


def bucket_baseline(table, venue_zone_id, times):
    """Typical y_baseline for each bucket's venue × weekday × clock slot."""
    keys = pd.DataFrame({"time_bin": times, "venue_zone_id": venue_zone_id,
                         "day_of_week": times.day_of_week, "slot": times.strftime("%H:%M")})
    return keys.merge(table, on=["venue_zone_id", "day_of_week", "slot"], how="left", validate="1:1")


def scenario_warnings(venue_zone_id, event_type, end, temp_f):
    warnings = []
    if (venue_zone_id, event_type) in LOW_DATA_PAIRS:
        warnings.append("low_data_event_type")
    if not TRAINING_TEMP_RANGE[0] <= temp_f <= TRAINING_TEMP_RANGE[1]:
        warnings.append("temp_outside_training")
    if end.year > SCHOOL_HOLIDAYS_KNOWN_UNTIL:
        warnings.append("school_holidays_unknown")
    return warnings


def simulate(artifacts, *, venue_zone_id, event_type, estimated_event_end, attendance=None, rain=None,
             temp_f=None):
    """Predicted curve for a what-if scenario; filled inputs are listed in defaults_used."""
    end = parse_end(estimated_event_end)
    defaults_used = [name for name, value in (("attendance", attendance), ("rain", rain), ("temp_f", temp_f))
                     if value is None]
    rain = "none" if rain is None else rain
    validate_scenario(venue_zone_id, event_type, attendance, rain, temp_f)
    if temp_f is None:
        temp_f = artifacts["defaults"]["temp_f"][str(venue_zone_id)][str(end.month)]
    times = prediction_buckets(end)
    weather = pd.DataFrame({"time_bin": times, "precipitation_mm": RAIN_MM[rain], "temp_f": temp_f})
    curve = predict_event_curve(artifacts["bundle"], venue_zone_id=venue_zone_id, event_type=event_type,
                                estimated_event_end=end, attendance_est=attendance, weather=weather,
                                baseline=bucket_baseline(artifacts["baseline"], venue_zone_id, times))
    return {"buckets": curve[list(BUCKET_FIELDS)].rename(columns=BUCKET_FIELDS).to_dict("records"),
            "is_weekend": int(end.day_of_week in WEEKEND_DAYS),
            "precipitation_mm": RAIN_MM[rain],
            "defaults_used": defaults_used,
            "warnings": scenario_warnings(venue_zone_id, event_type, end, temp_f)}
