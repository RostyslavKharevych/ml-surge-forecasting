"""Adversarial backend audit and Contract 3 verification without TestClient AnyIO portals."""

from datetime import date
import json
import math
from pathlib import Path

from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
import pandas as pd
from pydantic import ValidationError
import pytest

import src.api as api
from src.config import ARTIFACTS_DIR
from src.features.modeling import BUCKETS
from src.models import inference, simulate


DEMAND_BUCKET_KEYS = {
    "mins_since_end",
    "time_bin",
    "baseline",
    "actual",
    "predicted",
    "surge_actual",
    "surge_predicted",
}
SIMULATE_BUCKET_KEYS = {
    "mins_since_end",
    "time_bin",
    "baseline",
    "predicted",
    "surge_predicted",
}
BASE_SCENARIO = {
    "venue_zone_id": 189,
    "event_type": "basketball",
    "estimated_event_end": "2025-11-15 22:00:00",
}


def _call_simulate(payload: dict) -> tuple[int, dict]:
    """Invoke Pydantic Scenario validation + simulate_scenario + ScenarioError handler."""
    try:
        scenario = api.Scenario(**payload)
    except ValidationError as err:
        return 422, {"detail": err.errors()}
    try:
        body = api.simulate_scenario(scenario)
    except simulate.ScenarioError as err:
        resp = api.scenario_error(None, err)
        return resp.status_code, json.loads(resp.body)
    encoded = jsonable_encoder(body)
    json.dumps(encoded, allow_nan=False)
    return 200, encoded


def test_committed_artifacts_integrity():
    events = pd.read_parquet(ARTIFACTS_DIR / "events_2025.parquet")
    preds = pd.read_parquet(ARTIFACTS_DIR / "predictions_2025.parquet")
    typical = pd.read_parquet(ARTIFACTS_DIR / "typical_baseline.parquet")
    defaults = json.loads((ARTIFACTS_DIR / "simulate_defaults.json").read_text())
    metrics = json.loads((ARTIFACTS_DIR / "metrics.json").read_text())

    assert len(events) == 98
    assert len(preds) == 784
    assert preds["event_id"].nunique() == 98
    assert set(events["event_id"]) == set(preds["event_id"])
    assert len(typical) == 2 * 7 * 96
    assert not typical["y_baseline"].isna().any()
    assert len(defaults["temp_f"]["189"]) == 12
    assert len(defaults["temp_f"]["253"]) == 12
    assert {
        "baseline_rmse",
        "ridge_rmse",
        "lgbm_rmse",
        "rmse_reduction_pct",
        "top_features",
    }.issubset(metrics)


def test_contract3_demands_all_98_events_and_no_nan_inf():
    events = api.list_events()
    assert len(events) == 98

    for ev in events:
        buckets = api.event_demands(ev["event_id"])
        assert [b["mins_since_end"] for b in buckets] == list(BUCKETS)
        assert all(set(b) == DEMAND_BUCKET_KEYS for b in buckets)
        for b in buckets:
            assert b["predicted"] == pytest.approx(b["baseline"] + b["surge_predicted"])
            assert b["actual"] == pytest.approx(b["baseline"] + b["surge_actual"])
        encoded = jsonable_encoder(buckets)
        json.dumps(encoded, allow_nan=False)


def test_contract3_simulate_schema_and_no_nan_inf():
    status, body = _call_simulate({
        "venue_zone_id": 253,
        "event_type": "baseball",
        "estimated_event_end": "2025-08-10 21:45:00",
        "attendance": 35000,
        "rain": "light",
        "temp_f": 78.0,
    })
    assert status == 200
    assert set(body) == {"buckets", "is_weekend", "precipitation_mm", "defaults_used", "warnings"}
    buckets = body["buckets"]
    assert [b["mins_since_end"] for b in buckets] == list(BUCKETS)
    assert all(set(b) == SIMULATE_BUCKET_KEYS for b in buckets)
    for b in buckets:
        assert b["predicted"] == pytest.approx(b["baseline"] + b["surge_predicted"])


def test_train_serve_parity_against_predict_event_curve():
    events = pd.read_parquet(ARTIFACTS_DIR / "events_2025.parquet")
    sample = events[(events["attendance"].notna()) & (events["precipitation_mm"] == 0.0)].iloc[0]

    status, sim_body = _call_simulate({
        "venue_zone_id": int(sample["venue_zone_id"]),
        "event_type": str(sample["event_type"]),
        "estimated_event_end": pd.Timestamp(sample["event_end"]).strftime("%Y-%m-%d %H:%M:%S"),
        "attendance": int(sample["attendance"]),
        "rain": "none",
        "temp_f": float(sample["temp_f"]),
    })
    assert status == 200

    bundle = inference.load_bundle(ARTIFACTS_DIR / "model.joblib")
    times = pd.DatetimeIndex([pd.Timestamp(b["time_bin"]) for b in sim_body["buckets"]])
    weather = pd.DataFrame({
        "time_bin": times,
        "precipitation_mm": 0.0,
        "temp_f": float(sample["temp_f"]),
    })
    baseline = pd.DataFrame({
        "time_bin": times,
        "y_baseline": [b["baseline"] for b in sim_body["buckets"]],
    })
    inf_curve = inference.predict_event_curve(
        bundle,
        venue_zone_id=int(sample["venue_zone_id"]),
        event_type=str(sample["event_type"]),
        estimated_event_end=pd.Timestamp(sample["event_end"]),
        attendance_est=int(sample["attendance"]),
        weather=weather,
        baseline=baseline,
    )

    sim_surge = [b["surge_predicted"] for b in sim_body["buckets"]]
    assert sim_surge == pytest.approx(inf_curve["surge_delta_pred"].tolist(), abs=1e-12)


@pytest.mark.parametrize(
    "overrides",
    [
        {"venue_zone_id": 253, "event_type": "basketball"},
        {"venue_zone_id": 189, "event_type": "baseball"},
        {"venue_zone_id": 999, "event_type": "concert"},
        {"venue_zone_id": 189, "attendance": 0},
        {"venue_zone_id": 189, "attendance": -5},
        {"venue_zone_id": 189, "attendance": 19001},
        {"venue_zone_id": 253, "event_type": "baseball", "attendance": 42001},
        {"temp_f": -1.0},
        {"temp_f": 106.0},
        {"temp_f": math.nan},
        {"rain": "monsoon"},
        {"attendance": "15000"},
        {"attendance": True},
        {"unknown_field": 1},
    ],
)
def test_simulate_validation_rejects_invalid_inputs_with_422(overrides):
    status, _ = _call_simulate({**BASE_SCENARIO, **overrides})
    assert status == 422


@pytest.mark.parametrize(
    "overrides,expected_default",
    [
        ({"venue_zone_id": 189, "attendance": 1}, None),
        ({"venue_zone_id": 189, "attendance": 19000}, None),
        ({"venue_zone_id": 253, "event_type": "baseball", "attendance": 42000}, None),
        ({"attendance": None}, "attendance"),
        ({"temp_f": 0.0}, None),
        ({"temp_f": 105.0}, None),
        ({"temp_f": None}, "temp_f"),
    ],
)
def test_simulate_accepts_valid_boundary_inputs_and_tracks_defaults(overrides, expected_default):
    status, body = _call_simulate({**BASE_SCENARIO, **overrides})
    assert status == 200
    assert len(body["buckets"]) == 8
    if expected_default is not None:
        assert expected_default in body["defaults_used"]


@pytest.mark.parametrize(
    "overrides,expected_warning",
    [
        ({"venue_zone_id": 253, "event_type": "concert"}, "low_data_event_type"),
        ({"temp_f": 5.0}, "temp_outside_training"),
        ({"temp_f": 98.0}, "temp_outside_training"),
        ({"estimated_event_end": "2026-12-15 22:00"}, "school_holidays_unknown"),
    ],
)
def test_simulate_warning_triggers(overrides, expected_warning):
    status, body = _call_simulate({**BASE_SCENARIO, **overrides})
    assert status == 200
    assert expected_warning in body["warnings"]


@pytest.mark.parametrize(
    "end_ts,expected_anchor",
    [
        ("2025-11-02 01:30", "2025-11-02T01:30:00"),
        ("2025-03-09 02:30", "2025-03-09T02:30:00"),
        ("2025-11-15 22:07", "2025-11-15T22:00:00"),
    ],
)
def test_simulate_dst_transitions_and_unfloored_timestamps(end_ts, expected_anchor):
    status, body = _call_simulate({**BASE_SCENARIO, "estimated_event_end": end_ts})
    assert status == 200
    assert len(body["buckets"]) == 8
    bucket_zero = [b for b in body["buckets"] if b["mins_since_end"] == 0][0]
    assert bucket_zero["time_bin"] == expected_anchor


def test_demands_404_and_events_filtering():
    with pytest.raises(HTTPException) as exc:
        api.event_demands("does_not_exist")
    assert exc.value.status_code == 404

    citi = api.list_events(venue_zone_id=253)
    assert len(citi) == 31
    assert all(e["venue_zone_id"] == 253 for e in citi)

    sept = api.list_events(date_from=date(2025, 9, 1), date_to=date(2025, 9, 30))
    assert sept
    assert all("2025-09-01" <= str(e["event_start"])[:10] <= "2025-09-30" for e in sept)

    assert api.list_events(venue_zone_id=253, event_type="basketball") == []


def test_documented_routes_inventory():
    paths = {r.path for r in api.app.routes if hasattr(r, "methods")}
    assert {"/events", "/demands/{event_id}", "/simulate", "/simulate/options", "/metrics"}.issubset(paths)


def test_contract3_metrics_endpoint_schema_and_finite_json():
    body = api.model_metrics()
    encoded = jsonable_encoder(body)
    json.dumps(encoded, allow_nan=False)

    assert set(encoded) == {
        "split_info",
        "models",
        "selection_reason",
        "shap_importance",
        "by_offset",
        "by_slice",
        "scatter_points",
    }
    assert encoded["split_info"]["test_events"] == 98
    assert encoded["split_info"]["test_buckets"] == 784
    assert set(encoded["models"]) == {"baseline", "ridge", "xgboost", "lightgbm"}
    assert encoded["models"]["lightgbm"]["is_primary"] is True
    assert all(
        {"label", "rmse", "mae", "rmse_reduction_pct", "is_primary"} == set(m)
        for m in encoded["models"].values()
    )

    shap_list = encoded["shap_importance"]
    assert 1 <= len(shap_list) <= 12
    assert [s["mean_abs_shap"] for s in shap_list] == sorted(
        (s["mean_abs_shap"] for s in shap_list), reverse=True
    )

    assert [row["mins_since_end"] for row in encoded["by_offset"]] == list(BUCKETS)
    assert sum(row["event_count"] for row in encoded["by_slice"]) == 98
    assert len(encoded["scatter_points"]) == 784
    assert all(
        {"event_id", "venue_zone_id", "event_type", "mins_since_end", "surge_actual", "surge_predicted"}
        == set(pt)
        for pt in encoded["scatter_points"]
    )
