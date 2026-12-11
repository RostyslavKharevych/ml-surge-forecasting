"""Export three focused single-day (24h, 96-bucket) showcases for LandingOverview.

Re-aggregates the selected calendar dates from cleaned TLC trip partitions via
`aggregate_venue_demand` (falling back to `master_feature_matrix_15min.parquet`)
so `weighted_demand`, `avg_fare`, `avg_driver_pay`, and `typical_baseline.parquet`
share the exact same `VENUE_CONFIG` spatial weights, and overlays LightGBM
predictions over each event's `-30m` to `+75m` egress window.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    VENUE_CONFIG,
    VENUE_ZONE_IDS,
)
from src.features.features import aggregate_venue_demand
from src.ingestion.citi_field_ingest import CONCERTS_BY_YEAR
from src.models.inference import load_bundle, predict_rows

VENUE_NAMES = {
    181: "Barclays Center",
    93: "Citi Field",
}
ZONE_TO_VENUE = {zone_id: venue for venue, zone_id in VENUE_ZONE_IDS.items()}
DEFAULT_OUTPUT = PROJECT_ROOT / "frontend" / "public" / "data" / "showcase_week.json"

SHOWCASE_SPECS = [
    {
        "key": "barclays_concert_20250927",
        "event_id": "BARCLAYS_20250927_1900",
        "venue_zone_id": 181,
        "date": "2025-09-27",
        "label": "Barclays · NBA YoungBoy (Sep 27)",
        "title": "NBA YoungBoy",
        "source_url": "https://www.barclayscenter.com/events/detail/nba-youngboy-2025",
        "is_holdout_2025": True,
    },
    {
        "key": "zach_bryan_20241218",
        "event_id": "BARCLAYS_20241218_1900",
        "venue_zone_id": 181,
        "date": "2024-12-18",
        "label": "Barclays · Zach Bryan (Dec 18)",
        "is_holdout_2025": False,
    },
    {
        "key": "mets_game_20250916",
        "event_id": "CITI_FIELD_20250916_1910",
        "venue_zone_id": 93,
        "date": "2025-09-16",
        "label": "Citi Field · Mets Game (Sep 16)",
        "is_holdout_2025": True,
    },
]


def _format_slug_title(slug: str) -> str:
    """Turn a Barclays event URL slug into a readable event title."""
    cleaned = re.sub(r"-\d{8}$", "", slug)
    cleaned = re.sub(r"-(?:12-)?202[45]$", "", cleaned)
    words = []
    for part in cleaned.split("-"):
        if not part:
            continue
        if part.lower() == "vs":
            words.append("vs.")
        elif part.lower() in {"nba", "wnba", "a10", "aapi", "nyc"}:
            words.append(part.upper())
        else:
            words.append(part.capitalize())
    return " ".join(words)


def _load_barclays_slug_titles() -> dict[str, list[str]]:
    """Map YYYY-MM-DD -> list of candidate titles from discovery_all.csv when present."""
    path = INTERIM_DATA_DIR / "events" / "barclays_2024" / "discovery_all.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    by_date: dict[str, list[str]] = {}
    for row in df.itertuples(index=False):
        slug = str(row.event_url).rstrip("/").rsplit("/", 1)[-1]
        if slug == "usher-122024":
            continue
        title = _format_slug_title(slug)
        for day in json.loads(row.calendar_dates):
            by_date.setdefault(day, []).append(title)
    return by_date


def _load_citi_concert_titles() -> dict[str, str]:
    """Map YYYY-MM-DD -> concert headliner from configured Citi Field concerts."""
    titles: dict[str, str] = {}
    for items in CONCERTS_BY_YEAR.values():
        for item in items:
            titles[str(item["event_date"])] = str(item["event_name"])
    return titles


def _pick_event_title(
    venue_zone_id: int,
    event_type: str,
    event_start: pd.Timestamp,
    barclays_titles: dict[str, list[str]],
    citi_concerts: dict[str, str],
) -> str:
    day = event_start.strftime("%Y-%m-%d")
    if venue_zone_id == 181:
        candidates = barclays_titles.get(day, [])
        if candidates:
            if event_type == "basketball":
                bball = [
                    c for c in candidates
                    if "Nets" in c or "Liberty" in c or "Classic" in c or "Basketball" in c
                ]
                if len(bball) == 1:
                    return bball[0]
                if len(bball) > 1:
                    non_nba = [c for c in bball if "Nets" not in c and "Liberty" not in c]
                    nba = [c for c in bball if "Nets" in c or "Liberty" in c]
                    if event_start.hour < 16 and non_nba:
                        return non_nba[0]
                    if nba:
                        return nba[0]
            else:
                non_bball = [
                    c for c in candidates
                    if "Nets" not in c and "Liberty" not in c and "Classic" not in c
                ]
                if non_bball:
                    return non_bball[0]
            return candidates[0]
    elif venue_zone_id == 93:
        if event_type == "concert" and day in citi_concerts:
            return citi_concerts[day]
        if event_type == "baseball":
            return "New York Mets Home Game"

    pretty_type = event_type.replace("_", " ").title()
    return f"{VENUE_NAMES[venue_zone_id]} {pretty_type}"


def _venue_from_event_id(event_id: str) -> int:
    if event_id.startswith("BARCLAYS_"):
        return 181
    if event_id.startswith("CITI_FIELD_"):
        return 93
    raise ValueError(f"Unrecognized event_id venue prefix: {event_id}")


def load_events_catalog() -> pd.DataFrame:
    """Build per-event catalog from model_dataset.parquet (and event_dataset.parquet if present)."""
    event_dataset_path = PROCESSED_DATA_DIR / "event_dataset.parquet"
    model_dataset_path = PROCESSED_DATA_DIR / "model_dataset.parquet"
    if not model_dataset_path.exists():
        # Held-out examples can be rebuilt from serving artifacts without retraining.
        catalog = pd.read_parquet(ARTIFACTS_DIR / "events_2025.parquet").rename(
            columns={"attendance": "attendance_est"}
        )
        barclays_titles = _load_barclays_slug_titles()
        citi_concerts = _load_citi_concert_titles()
        catalog["title"] = [
            _pick_event_title(int(row.venue_zone_id), str(row.event_type), row.event_start,
                              barclays_titles, citi_concerts)
            for row in catalog.itertuples(index=False)
        ]
        return catalog

    md = pd.read_parquet(model_dataset_path)
    md["time_bin"] = pd.to_datetime(md["time_bin"])
    md["venue_zone_id"] = md["event_id"].map(_venue_from_event_id)

    starts = md["event_id"].str.extract(r"^(?:BARCLAYS|CITI_FIELD)_(\d{8}_\d{4})$", expand=False)
    md["event_start"] = pd.to_datetime(starts, format="%Y%m%d_%H%M")

    if event_dataset_path.exists():
        ed = pd.read_parquet(event_dataset_path)[["event_id", "event_end"]].drop_duplicates("event_id")
        md = md.merge(ed, on="event_id", how="left")
    else:
        ends = md[md["mins_since_end"] == 0].set_index("event_id")["time_bin"]
        md["event_end"] = md["event_id"].map(ends)

    barclays_titles = _load_barclays_slug_titles()
    citi_concerts = _load_citi_concert_titles()

    grouped = (
        md.sort_values(["event_id", "mins_since_end"])
        .groupby("event_id", as_index=False)
        .agg(
            venue_zone_id=("venue_zone_id", "first"),
            event_type=("event_type", "first"),
            event_start=("event_start", "first"),
            event_end=("event_end", "first"),
            attendance_est=("attendance_est", "first"),
        )
    )
    grouped["title"] = [
        _pick_event_title(
            int(row.venue_zone_id),
            str(row.event_type),
            row.event_start,
            barclays_titles,
            citi_concerts,
        )
        for row in grouped.itertuples(index=False)
    ]
    return grouped.sort_values("event_start").reset_index(drop=True)


def load_venue_15min_series(
    venue_zone_id: int,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> pd.DataFrame:
    """Load continuous 15-min series for [start_ts, end_ts] using current VENUE_CONFIG weights.

    Prefers re-aggregating `data/interim/cleaned_venue_trips_YYYY-MM.parquet` via
    `aggregate_venue_demand`; falls back to `master_feature_matrix_15min.parquet`
    if interim files for the target months are unavailable.
    """
    venue_name = ZONE_TO_VENUE[venue_zone_id]
    months = sorted(
        {(ts.year, ts.month) for ts in pd.date_range(start_ts - pd.Timedelta(days=1), end_ts + pd.Timedelta(days=1), freq="D")}
    )

    interim_parts: list[pd.DataFrame] = []
    missing_months: list[tuple[int, int]] = []
    for year, month in months:
        path = INTERIM_DATA_DIR / f"cleaned_venue_trips_{year}-{month:02d}.parquet"
        if path.exists():
            trips = pd.read_parquet(path)
            agg = aggregate_venue_demand(trips, venue_name, VENUE_CONFIG[venue_name])
            interim_parts.append(agg)
        else:
            missing_months.append((year, month))

    if interim_parts and not missing_months:
        raw = pd.concat(interim_parts, ignore_index=True)
    else:
        master_path = PROCESSED_DATA_DIR / "master_feature_matrix_15min.parquet"
        if not master_path.exists():
            raise FileNotFoundError(
                f"Neither complete cleaned interim parquets nor {master_path} exist for {months}."
            )
        master = pd.read_parquet(master_path)
        raw = master[master["venue"] == venue_name].copy()

    raw["timestamp_15m"] = pd.to_datetime(raw["timestamp_15m"])
    raw = raw.drop_duplicates(subset=["timestamp_15m"], keep="last").set_index("timestamp_15m")

    grid = pd.date_range(start=start_ts, end=end_ts, freq="15min", name="timestamp_15m")
    aligned = raw.reindex(grid)
    aligned["weighted_demand"] = aligned["weighted_demand"].fillna(0.0)
    for col in ("mean_base_fare", "mean_driver_pay"):
        aligned[col] = aligned[col].ffill().bfill().fillna(0.0)

    aligned = aligned.reset_index()
    aligned["venue_zone_id"] = venue_zone_id
    aligned["day_of_week"] = aligned["timestamp_15m"].dt.day_of_week
    aligned["slot"] = aligned["timestamp_15m"].dt.strftime("%H:%M")

    baseline_df = pd.read_parquet(ARTIFACTS_DIR / "typical_baseline.parquet")
    aligned = aligned.merge(
        baseline_df,
        on=["venue_zone_id", "day_of_week", "slot"],
        how="left",
        validate="m:1",
    )
    aligned["baseline"] = aligned["y_baseline"].fillna(0.0)
    if "fare_baseline" in aligned.columns:
        aligned["fare_baseline"] = aligned["fare_baseline"].fillna(aligned["mean_base_fare"])
    else:
        aligned["fare_baseline"] = aligned["mean_base_fare"]
    if "pay_baseline" in aligned.columns:
        aligned["pay_baseline"] = aligned["pay_baseline"].fillna(aligned["mean_driver_pay"])
    else:
        aligned["pay_baseline"] = aligned["mean_driver_pay"]
    aligned["surge_delta"] = aligned["weighted_demand"] - aligned["baseline"]
    return aligned


def _predicted_total_map(
    event_id: str,
    venue_zone_id: int,
    series_df: pd.DataFrame,
    baseline_col: str,
    p25: pd.DataFrame,
    p25_total_col: str,
    model_dataset: pd.DataFrame,
    bundle: dict[str, Any] | None,
) -> dict[pd.Timestamp, float]:
    if not p25.empty and p25_total_col in p25.columns and not p25[p25_total_col].isna().any():
        return dict(zip(pd.to_datetime(p25["time_bin"]), p25[p25_total_col].astype(float)))
    if bundle is None:
        return {}
    sub_md = model_dataset[model_dataset["event_id"] == event_id].copy()
    if sub_md.empty:
        return {}
    sub_md["venue_zone_id"] = venue_zone_id
    raw_preds = predict_rows(bundle, sub_md)
    base_lookup = dict(zip(pd.to_datetime(series_df["timestamp_15m"]), series_df[baseline_col].astype(float)))
    target_mode = bundle.get("target_mode", "additive")
    result: dict[pd.Timestamp, float] = {}
    for ts, raw_val in zip(pd.to_datetime(sub_md["time_bin"]), raw_preds):
        base_val = base_lookup.get(ts)
        if base_val is None or pd.isna(base_val):
            continue
        if target_mode == "log_ratio":
            result[ts] = float(base_val * np.exp(float(raw_val)))
        else:
            result[ts] = float(base_val + float(raw_val))
    return result


def build_single_day_showcase(
    spec: dict[str, Any],
    events: pd.DataFrame,
    model_dataset: pd.DataFrame,
    predictions_2025: pd.DataFrame,
    bundle: dict[str, Any],
    fare_bundle: dict[str, Any] | None = None,
    pay_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a 96-bucket (00:00 -> 23:45) single-day showcase with LightGBM egress curves."""
    event_id = str(spec["event_id"])
    venue_zone_id = int(spec["venue_zone_id"])
    day_str = str(spec["date"])
    day_start = pd.Timestamp(f"{day_str} 00:00:00")
    day_end = pd.Timestamp(f"{day_str} 23:45:00")

    ev_matches = events[events["event_id"] == event_id]
    if ev_matches.empty:
        raise ValueError(f"Showcase event_id not found in catalog: {event_id}")
    ev = ev_matches.iloc[0]

    series_df = load_venue_15min_series(venue_zone_id, day_start, day_end).copy()
    if len(series_df) != 96:
        raise ValueError(f"Expected 96 buckets for {day_str}, got {len(series_df)}")

    # LightGBM predictions over -30m .. +75m egress window (demand, fare, driver pay)
    p25 = predictions_2025[predictions_2025["event_id"] == event_id]
    demand_pred_map = _predicted_total_map(
        event_id, venue_zone_id, series_df, "baseline", p25, "y_total_pred", model_dataset, bundle,
    )
    fare_pred_map = _predicted_total_map(
        event_id, venue_zone_id, series_df, "fare_baseline", p25, "fare_total_pred", model_dataset, fare_bundle,
    )
    pay_pred_map = _predicted_total_map(
        event_id, venue_zone_id, series_df, "pay_baseline", p25, "pay_total_pred", model_dataset, pay_bundle,
    )

    series_df["predicted"] = [
        round(demand_pred_map[row.timestamp_15m], 2)
        if row.timestamp_15m in demand_pred_map
        else None
        for row in series_df.itertuples(index=False)
    ]
    series_df["fare_predicted"] = [
        round(fare_pred_map[row.timestamp_15m], 2)
        if row.timestamp_15m in fare_pred_map
        else None
        for row in series_df.itertuples(index=False)
    ]
    series_df["pay_predicted"] = [
        round(pay_pred_map[row.timestamp_15m], 2)
        if row.timestamp_15m in pay_pred_map
        else None
        for row in series_df.itertuples(index=False)
    ]

    # Peak & window KPIs computed directly from the 96-bucket day
    egress_start = pd.Timestamp(ev.event_end).floor("15min") - pd.Timedelta(minutes=30)
    egress_end = pd.Timestamp(ev.event_end).floor("15min") + pd.Timedelta(minutes=75)
    egress_slice = series_df[
        (series_df["timestamp_15m"] >= egress_start) & (series_df["timestamp_15m"] <= egress_end)
    ]
    peak_src = egress_slice if not egress_slice.empty else series_df
    peak_idx = int(peak_src["weighted_demand"].idxmax())
    peak_row = series_df.loc[peak_idx]

    peak_demand = float(peak_row["weighted_demand"])
    peak_baseline = float(peak_row["baseline"])
    peak_surge_delta = peak_demand - peak_baseline
    peak_surge_pct = round((peak_surge_delta / max(1.0, peak_baseline)) * 100)
    peak_fare = float(peak_row["mean_base_fare"])
    peak_driver_pay = float(peak_row["mean_driver_pay"])

    # Baseline fare & driver pay at peak from clean-week typical baseline
    baseline_fare = float(peak_row["fare_baseline"]) if pd.notna(peak_row["fare_baseline"]) else peak_fare
    baseline_driver_pay = float(peak_row["pay_baseline"]) if pd.notna(peak_row["pay_baseline"]) else peak_driver_pay

    # Cool-down drop: compare peak_fare to lowest fare in [peak + 30m, peak + 75m] (or end of day)
    cooldown_window = series_df.iloc[min(95, peak_idx + 2):min(96, peak_idx + 6)]
    if not cooldown_window.empty:
        cool_idx = int(cooldown_window["mean_base_fare"].idxmin())
        cool_row = series_df.loc[cool_idx]
        cooldown_fare = float(cool_row["mean_base_fare"])
        cooldown_ts = cool_row["timestamp_15m"].isoformat()
        cooldown_drop_pct = max(0, round(((peak_fare - cooldown_fare) / max(0.01, peak_fare)) * 100))
    else:
        cooldown_fare = peak_fare
        cooldown_ts = peak_row["timestamp_15m"].isoformat()
        cooldown_drop_pct = 0

    staging_ts = (peak_row["timestamp_15m"] - pd.Timedelta(minutes=15)).isoformat()

    series_records = [
        {
            "ts": row.timestamp_15m.isoformat(),
            "weighted_demand": round(float(row.weighted_demand), 2),
            "baseline": round(float(row.baseline), 2),
            "predicted": None if pd.isna(row.predicted) else round(float(row.predicted), 2),
            "avg_fare": round(float(row.mean_base_fare), 2),
            "fare_baseline": round(float(row.fare_baseline), 2),
            "fare_predicted": None if pd.isna(row.fare_predicted) else round(float(row.fare_predicted), 2),
            "avg_driver_pay": round(float(row.mean_driver_pay), 2),
            "pay_baseline": round(float(row.pay_baseline), 2),
            "pay_predicted": None if pd.isna(row.pay_predicted) else round(float(row.pay_predicted), 2),
        }
        for row in series_df.itertuples(index=False)
    ]

    return {
        "key": str(spec["key"]),
        "label": str(spec["label"]),
        "is_holdout_2025": bool(spec["is_holdout_2025"]),
        "venue_zone_id": venue_zone_id,
        "venue_name": VENUE_NAMES[venue_zone_id],
        "date": day_str,
        "event": {
            "event_id": event_id,
            "title": str(spec.get("title", ev.title)),
            "event_type": str(ev.event_type),
            "event_start": pd.Timestamp(ev.event_start).isoformat(),
            "event_end": pd.Timestamp(ev.event_end).isoformat(),
            "attendance_est": None if pd.isna(ev.attendance_est) else int(ev.attendance_est),
            "peak_ts": peak_row["timestamp_15m"].isoformat(),
            "peak_demand": round(peak_demand, 2),
            "peak_baseline": round(peak_baseline, 2),
            "peak_surge_delta": round(peak_surge_delta, 2),
            "peak_surge_pct": int(peak_surge_pct),
            "staging_ts": staging_ts,
            "baseline_driver_pay": round(baseline_driver_pay, 2),
            "peak_driver_pay": round(peak_driver_pay, 2),
            "baseline_fare": round(baseline_fare, 2),
            "peak_fare": round(peak_fare, 2),
            "cooldown_ts": cooldown_ts,
            "cooldown_fare": round(cooldown_fare, 2),
            "cooldown_drop_pct": int(cooldown_drop_pct),
        },
        "series": series_records,
    }


def export_showcase(output_path: Path = DEFAULT_OUTPUT, event_ids: list[str] | None = None) -> Path:
    events = load_events_catalog()
    dataset_path = PROCESSED_DATA_DIR / "model_dataset.parquet"
    model_dataset = pd.read_parquet(dataset_path) if dataset_path.exists() else pd.DataFrame(columns=["event_id", "time_bin"])
    model_dataset["time_bin"] = pd.to_datetime(model_dataset["time_bin"])
    predictions_2025 = pd.read_parquet(ARTIFACTS_DIR / "predictions_2025.parquet")
    bundle = load_bundle(ARTIFACTS_DIR / "model.joblib")
    fare_path = ARTIFACTS_DIR / "fare_model.joblib"
    pay_path = ARTIFACTS_DIR / "pay_model.joblib"
    fare_bundle = load_bundle(fare_path) if fare_path.exists() else None
    pay_bundle = load_bundle(pay_path) if pay_path.exists() else None

    selected = set(event_ids) if event_ids else {spec["event_id"] for spec in SHOWCASE_SPECS}
    unknown = selected - {spec["event_id"] for spec in SHOWCASE_SPECS}
    if unknown:
        raise ValueError(f"Unknown showcase events: {sorted(unknown)}")
    cached = {}
    if event_ids and output_path.exists():
        cached = {sc["event"]["event_id"]: sc for sc in json.loads(output_path.read_text())["showcases"]}
    showcases = []
    for spec in SHOWCASE_SPECS:
        if spec["event_id"] in selected:
            showcases.append(build_single_day_showcase(
                spec, events, model_dataset, predictions_2025, bundle, fare_bundle, pay_bundle))
        elif spec["event_id"] in cached:
            showcases.append(cached[spec["event_id"]])
        else:
            raise ValueError(f"No cached example for {spec['event_id']}; rebuild it explicitly")
    payload = {
        "default_key": SHOWCASE_SPECS[0]["key"],
        "showcases": showcases,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--event-id", action="append", help="Rebuild only these configured events; preserve other cached examples")
    args = parser.parse_args()
    out = export_showcase(args.output, args.event_id)
    data = json.loads(out.read_text(encoding="utf-8"))
    for sc in data["showcases"]:
        ev = sc["event"]
        pred_count = sum(1 for pt in sc["series"] if pt["predicted"] is not None)
        print(
            f"{sc['key']} ({sc['label']}) | {len(sc['series'])} buckets ({pred_count} predicted) | "
            f"peak={ev['peak_demand']} vs {ev['peak_baseline']} (+{ev['peak_surge_delta']} / +{ev['peak_surge_pct']}%) | "
            f"pay=${ev['peak_driver_pay']} | fare=${ev['baseline_fare']}->${ev['peak_fare']} (-{ev['cooldown_drop_pct']}% @ {ev['cooldown_ts'][11:16]})"
        )
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
