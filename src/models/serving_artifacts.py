"""One-time build of the small committed tables the API serves (backend-preparation rows 6, 7, 12),
so the API never reads the ignored data/processed/ files."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from src.config import PROCESSED_DATA_DIR, VENUE_ZONE_IDS
from src.features.baseline import affected_slots
from src.features.features import consolidate_demand_matrices
from src.features.modeling import TARGET, chronological_split, predictor_frame
from src.ingestion.weather import load_weather
from src.models.evaluate import compute_metrics, rmse_improvement
from src.models.holdout import RIDGE_PARAMS
from src.models.inference import load_bundle
from src.models.train import XGB_FIXED_PARAMS
from src.processing.events import is_holiday, load_events

EVENT_COLUMNS = ["event_id", "venue_zone_id", "event_type", "event_start", "event_end", "end_time_basis",
                 "attendance", "is_weekend", "precipitation_mm", "temp_f"]
XGB_SELECTED_PARAMS = {"max_depth": 3, "n_estimators": 250}
SELECTION_REASON = (
    "Selected for non-linear interaction capture, native missing-attendance handling, "
    "and superior egress peak timing."
)


def event_rows(event_dataset, event_ids):
    """One row per listed Event: its fields, weekend at the bucket holding Event End, max rain
    and median temperature over the Prediction Window."""
    rows = event_dataset[event_dataset.event_id.isin(event_ids)]
    events = (rows[rows.minutes_since_end == 0].set_index("event_id")
              .drop(columns=["precipitation_mm", "temp_f"])
              .join(rows.groupby("event_id").agg(precipitation_mm=("precipitation_mm", "max"),
                                                 temp_f=("temp_f", "median")))
              .reset_index())
    events["venue_zone_id"] = events.venue.map(VENUE_ZONE_IDS)
    return events[EVENT_COLUMNS].sort_values("event_id").reset_index(drop=True)


def typical_baseline(demand, events):
    """Median Weighted Demand (and fare/pay when present) per venue × weekday × 15-min clock slot
    over clean slots (not an Affected Slot, not a holiday)."""
    clean = demand[~affected_slots(demand, events) & ~is_holiday(demand.timestamp_15m)]
    ts = clean.timestamp_15m
    agg_spec = {"y_baseline": ("weighted_demand", "median")}
    if "mean_base_fare" in clean.columns:
        agg_spec["fare_baseline"] = ("mean_base_fare", "median")
    if "mean_driver_pay" in clean.columns:
        agg_spec["pay_baseline"] = ("mean_driver_pay", "median")
    table = (clean.groupby([clean.venue.map(VENUE_ZONE_IDS).rename("venue_zone_id"), ts.dt.day_of_week.rename("day_of_week"),
                            ts.dt.strftime("%H:%M").rename("slot")])
             .agg(**agg_spec).reset_index())
    expected = len(VENUE_ZONE_IDS) * 7 * 96
    if len(table) != expected or table[list(agg_spec)].isna().any().any():
        raise ValueError(f"typical baseline needs {expected} complete slots, got {len(table)}")
    return table


def temp_defaults(split_rows, weather):
    """Median Venue Weather temp_f per venue × calendar month, over the training split's time range.
    Archive buckets rather than training Event rows: Citi Field has no training Events Nov–Feb."""
    train = split_rows[split_rows.split == "train"].time_bin
    window = weather[weather.timestamp_15m.between(train.min(), train.max())]
    medians = window.groupby([window.venue.map(VENUE_ZONE_IDS), window.timestamp_15m.dt.month]).temp_f.median()
    defaults = {str(zone): {str(month): float(medians[(zone, month)]) for month in range(1, 13)}
                for zone in VENUE_ZONE_IDS.values()}
    return {"temp_f": defaults}


def _date_span(frame: pd.DataFrame) -> str:
    dates = frame["event_start"].dt.date
    return f"{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}"


def evaluation_summary(
    dataset: pd.DataFrame,
    predictions: pd.DataFrame,
    events: pd.DataFrame,
    bundle: dict,
    top_n_shap: int = 12,
) -> dict:
    """Build the Contract 3 GET /metrics payload from frozen holdout artifacts."""
    rows = chronological_split(dataset)
    train = rows[rows.split == "train"]
    val = rows[rows.split == "val"]
    test = rows[rows.split == "test"].reset_index(drop=True)

    X_train = bundle["preprocessor"].transform(predictor_frame(train))
    X_test = bundle["preprocessor"].transform(predictor_frame(test))
    y_train = train[TARGET].to_numpy(dtype=float)
    y_test = test[TARGET].to_numpy(dtype=float)

    ridge_pred = Ridge(**RIDGE_PARAMS).fit(X_train, y_train).predict(X_test)
    xgb_pred = XGBRegressor(**XGB_SELECTED_PARAMS, **XGB_FIXED_PARAMS).fit(X_train, y_train).predict(X_test)

    p_actual = predictions["surge_delta_actual"].to_numpy(dtype=float)
    p_lgbm = predictions["surge_delta_pred"].to_numpy(dtype=float)
    base_metrics = compute_metrics(p_actual, np.zeros(len(p_actual)))
    lgbm_metrics = compute_metrics(p_actual, p_lgbm)
    ridge_metrics = compute_metrics(y_test, ridge_pred)
    xgb_metrics = compute_metrics(y_test, xgb_pred)

    def _model_entry(label: str, m: dict, is_primary: bool = False) -> dict:
        return {
            "label": label,
            "rmse": float(m["rmse"]),
            "mae": float(m["mae"]),
            "rmse_reduction_pct": float(rmse_improvement(base_metrics["rmse"], m["rmse"])),
            "is_primary": is_primary,
        }

    models = {
        "baseline": _model_entry("Zero-Surge Baseline", base_metrics),
        "ridge": _model_entry("Ridge Regression", ridge_metrics),
        "xgboost": _model_entry("XGBoost Regressor", xgb_metrics),
        "lightgbm": _model_entry("LightGBM Regressor", lgbm_metrics, is_primary=True),
    }

    if hasattr(bundle["model"], "shap_values"):
        shap_values = np.asarray(bundle["model"].shap_values(predictor_frame(test)), dtype=float)
    else:
        shap_values = np.asarray(shap.TreeExplainer(bundle["model"]).shap_values(X_test), dtype=float)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_df = (
        pd.DataFrame({"feature": bundle["feature_names"], "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .head(top_n_shap)
    )
    shap_importance = [
        {"feature": str(row.feature), "mean_abs_shap": float(row.mean_abs_shap)}
        for row in shap_df.itertuples(index=False)
    ]

    joined = predictions.merge(
        events[["event_id", "venue_zone_id", "event_type"]],
        on="event_id",
        how="left",
        validate="m:1",
    )

    by_offset = []
    for offset, part in joined.groupby("mins_since_end", sort=True):
        m = compute_metrics(part["surge_delta_actual"], part["surge_delta_pred"])
        by_offset.append({
            "mins_since_end": int(offset),
            "rmse": float(m["rmse"]),
            "mae": float(m["mae"]),
            "mean_actual": float(part["surge_delta_actual"].mean()),
            "mean_pred": float(part["surge_delta_pred"].mean()),
        })

    by_slice = []
    for (zone_id, etype), part in joined.groupby(["venue_zone_id", "event_type"], sort=True):
        m = compute_metrics(part["surge_delta_actual"], part["surge_delta_pred"])
        by_slice.append({
            "venue_zone_id": int(zone_id),
            "event_type": str(etype),
            "event_count": int(part["event_id"].nunique()),
            "rmse": float(m["rmse"]),
            "mae": float(m["mae"]),
        })

    ordered = joined.sort_values(["venue_zone_id", "event_id", "mins_since_end"])
    scatter_points = [
        {
            "event_id": str(row.event_id),
            "venue_zone_id": int(row.venue_zone_id),
            "event_type": str(row.event_type),
            "mins_since_end": int(row.mins_since_end),
            "surge_actual": float(row.surge_delta_actual),
            "surge_predicted": float(row.surge_delta_pred),
        }
        for row in ordered.itertuples(index=False)
    ]

    return {
        "split_info": {
            "train_range": _date_span(train),
            "val_range": _date_span(val),
            "test_range": _date_span(test),
            "train_events": int(train["event_id"].nunique()),
            "val_events": int(val["event_id"].nunique()),
            "test_events": int(predictions["event_id"].nunique()),
            "test_buckets": int(len(predictions)),
        },
        "models": models,
        "selection_reason": SELECTION_REASON,
        "shap_importance": shap_importance,
        "by_offset": by_offset,
        "by_slice": by_slice,
        "scatter_points": scatter_points,
    }


def build_evaluation_summary(
    output: Path,
    dataset_path: Path = PROCESSED_DATA_DIR / "model_dataset.parquet",
) -> Path:
    """Compute and write `evaluation_summary.json` in `output`."""
    output = Path(output)
    summary = evaluation_summary(
        dataset=pd.read_parquet(dataset_path),
        predictions=pd.read_parquet(output / "predictions_2025.parquet"),
        events=pd.read_parquet(output / "events_2025.parquet"),
        bundle=load_bundle(output / "model.joblib"),
    )
    out_path = output / "evaluation_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return out_path


def build(output):
    output = Path(output)
    test_ids = set(pd.read_parquet(output / "predictions_2025.parquet").event_id)
    event_rows(pd.read_parquet(PROCESSED_DATA_DIR / "event_dataset.parquet"), test_ids).to_parquet(
        output / "events_2025.parquet", index=False)
    typical_baseline(consolidate_demand_matrices(), load_events()).to_parquet(
        output / "typical_baseline.parquet", index=False)
    split_rows = chronological_split(pd.read_parquet(PROCESSED_DATA_DIR / "model_dataset.parquet"))
    (output / "simulate_defaults.json").write_text(
        json.dumps(temp_defaults(split_rows, load_weather()), indent=2, allow_nan=False) + "\n")
    build_evaluation_summary(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/artifacts"))
    parser.add_argument(
        "--evaluation-only",
        action="store_true",
        help="Only rebuild evaluation_summary.json without rewriting parquet serving tables.",
    )
    args = parser.parse_args()
    if args.evaluation_only:
        build_evaluation_summary(args.output)
    else:
        build(args.output)


if __name__ == "__main__":
    main()
