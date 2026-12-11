"""/simulate scenario → 8-bucket demand curve, no HTTP (backend-preparation rows 2–6, 12, 14)."""

import json

import pandas as pd

from src.config import ARTIFACTS_DIR, VENUE_ZONE_IDS
from src.features.baseline import prediction_buckets
from src.features.modeling import WEEKEND_DAYS
from src.models.inference import load_bundle, predict_event_curve

BARCLAYS, CITI_FIELD = VENUE_ZONE_IDS["barclays"], VENUE_ZONE_IDS["citi_field"]
EVENT_TYPES = {BARCLAYS: ("basketball", "concert", "family_show", "circus", "comedy"),
               CITI_FIELD: ("baseball", "concert")}
RAINY_MM = 2.5  # scenario rainfall (mm/hr) ensuring reliable wet-weather surge differentiation
CAPACITY = {BARCLAYS: 19_000, CITI_FIELD: 42_000}
LOW_DATA_PAIRS = {(CITI_FIELD, "concert")}
SCHOOL_HOLIDAYS_KNOWN_UNTIL = 2025  # last year of the NYC school list in src/processing/events.py
BUCKET_FIELDS = {
    "mins_since_end": "mins_since_end",
    "time_bin": "time_bin",
    "y_baseline": "baseline",
    "y_total_pred": "predicted",
    "surge_delta_pred": "surge_predicted",
    "fare_baseline": "fare_baseline",
    "fare_predicted": "fare_predicted",
    "pay_baseline": "pay_baseline",
    "pay_predicted": "pay_predicted",
}


class ScenarioError(ValueError):
    """An invalid scenario input; the API returns it as 422."""


def load_artifacts(folder=ARTIFACTS_DIR):
    """Model bundles, typical baseline and temp_f defaults, loaded once by the caller."""
    fare_path = folder / "fare_model.joblib"
    pay_path = folder / "pay_model.joblib"
    return {
        "bundle": load_bundle(folder / "model.joblib"),
        "fare_bundle": load_bundle(fare_path) if fare_path.exists() else None,
        "pay_bundle": load_bundle(pay_path) if pay_path.exists() else None,
        "baseline": pd.read_parquet(folder / "typical_baseline.parquet"),
        "defaults": json.loads((folder / "simulate_defaults.json").read_text()),
    }


def parse_end(value):
    try:
        end = pd.Timestamp(value)
    except (ValueError, TypeError):
        raise ScenarioError(f"estimated_event_end {value!r} is not a date and time") from None
    if pd.isna(end) or end.tzinfo is not None:
        raise ScenarioError("estimated_event_end must be a naive America/New_York date and time")
    return end


def validate_scenario(venue_zone_id, event_type, attendance, rain):
    allowed = EVENT_TYPES.get(venue_zone_id)
    if allowed is None or event_type not in allowed:
        raise ScenarioError(f"event_type {event_type!r} is not allowed at venue {venue_zone_id!r}; "
                            f"allowed: {allowed or EVENT_TYPES}")
    if attendance is not None and (not isinstance(attendance, int) or isinstance(attendance, bool)
                                   or not 1 <= attendance <= CAPACITY[venue_zone_id]):
        raise ScenarioError(f"attendance must be an integer from 1 to {CAPACITY[venue_zone_id]}")
    if rain is not None and not isinstance(rain, bool):
        raise ScenarioError("rain must be true or false")


def bucket_baseline(table, venue_zone_id, times):
    """Typical y_baseline for each bucket's venue × weekday × clock slot."""
    keys = pd.DataFrame({"time_bin": times, "venue_zone_id": venue_zone_id,
                         "day_of_week": times.day_of_week, "slot": times.strftime("%H:%M")})
    return keys.merge(table, on=["venue_zone_id", "day_of_week", "slot"], how="left", validate="1:1")


def scenario_warnings(venue_zone_id, event_type, end):
    warnings = []
    if (venue_zone_id, event_type) in LOW_DATA_PAIRS:
        warnings.append("low_data_event_type")
    if end.year > SCHOOL_HOLIDAYS_KNOWN_UNTIL:
        warnings.append("school_holidays_unknown")
    return warnings


def simulate(artifacts, *, venue_zone_id, event_type, estimated_event_end, attendance=None, rain=None):
    """Predicted curve for a what-if scenario; filled inputs are listed in defaults_used.
    temp_f is always the venue × month training median (not a scenario input)."""
    end = parse_end(estimated_event_end)
    defaults_used = [name for name, value in (("attendance", attendance), ("rain", rain)) if value is None]
    validate_scenario(venue_zone_id, event_type, attendance, rain)
    precipitation_mm = RAINY_MM if rain else 0.0
    temp_f = artifacts["defaults"]["temp_f"][str(venue_zone_id)][str(end.month)]
    times = prediction_buckets(end)
    weather = pd.DataFrame({"time_bin": times, "precipitation_mm": precipitation_mm, "temp_f": temp_f})
    base_frame = bucket_baseline(artifacts["baseline"], venue_zone_id, times)
    curve = predict_event_curve(artifacts["bundle"], venue_zone_id=venue_zone_id, event_type=event_type,
                                estimated_event_end=end, attendance_est=attendance, weather=weather,
                                baseline=base_frame[["time_bin", "y_baseline"]])
    for prefix, bundle_key, base_col in (
        ("fare", "fare_bundle", "fare_baseline"),
        ("pay", "pay_bundle", "pay_baseline"),
    ):
        comp_bundle = artifacts.get(bundle_key)
        if base_col in base_frame.columns and comp_bundle is not None:
            comp_base = base_frame[["time_bin", base_col]].rename(columns={base_col: "y_baseline"})
            comp_curve = predict_event_curve(comp_bundle, venue_zone_id=venue_zone_id, event_type=event_type,
                                             estimated_event_end=end, attendance_est=attendance,
                                             weather=weather, baseline=comp_base)
            curve[base_col] = comp_curve["y_baseline"]
            curve[f"{prefix}_predicted"] = comp_curve["y_total_pred"]
        elif base_col in base_frame.columns:
            curve[base_col] = base_frame[base_col].to_numpy(dtype=float)
            curve[f"{prefix}_predicted"] = None
        else:
            curve[base_col] = None
            curve[f"{prefix}_predicted"] = None

    out = curve[list(BUCKET_FIELDS)].rename(columns=BUCKET_FIELDS)
    out = out.astype(object).where(out.notna(), None)
    return {"buckets": out.to_dict("records"),
            "is_weekend": int(end.day_of_week in WEEKEND_DAYS),
            "precipitation_mm": precipitation_mm,
            "defaults_used": defaults_used,
            "warnings": scenario_warnings(venue_zone_id, event_type, end)}
