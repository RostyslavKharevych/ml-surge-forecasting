"""One-off export of Midtown South December Monday evening baseline + Demo Night egress simulation.

Reads a December NYC TLC HVFHV Parquet file (prefers 2025-12, falls back to 2024-12),
downloading only `fhvhv_tripdata_2025-12.parquet` to `data/raw/` if missing locally.
Filters trips for Mondays in December between 7:30 PM and 9:30 PM (9 x 15-minute buckets
centered around the 8:30 PM Demo Night exit) originating in Zone 164 (Midtown South /
Empire State Building, weight=1.0) and neighboring spillover zones (186 Penn Station /
Madison Sq West [0.6], 100 Garment District [0.6], 170 Murray Hill [0.2]).

Exports a compact static JSON payload to `frontend/src/data/demo_night_egress.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.dataset as ds
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT = PROJECT_ROOT / "frontend" / "src" / "data" / "demo_night_egress.json"
TLC_BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"

PRIMARY_ZONE = 164
SPILLOVER_ZONES = [186, 100, 170]
TARGET_ZONES = [PRIMARY_ZONE, *SPILLOVER_ZONES]

ZONE_META: dict[int, dict[str, Any]] = {
    164: {
        "zone_id": 164,
        "name": "Midtown South",
        "role": "primary",
        "weight": 1.0,
        "walk_note": "Empire State Building front door (350 Fifth Ave / 34th St)",
        "walk_minutes": 0,
        "egress_share": 0.60,
        "fare_spillover_factor": 1.0,
    },
    186: {
        "zone_id": 186,
        "name": "Penn Station / Madison Sq West",
        "role": "spillover",
        "weight": 0.6,
        "walk_note": "West along 34th St toward Penn Station (~4 min walk)",
        "walk_minutes": 4,
        "egress_share": 0.18,
        "fare_spillover_factor": 0.40,
    },
    100: {
        "zone_id": 100,
        "name": "Garment District",
        "role": "spillover",
        "weight": 0.6,
        "walk_note": "Northwest past 6th Ave / Herald Sq (~4 min walk)",
        "walk_minutes": 4,
        "egress_share": 0.17,
        "fare_spillover_factor": 0.40,
    },
    170: {
        "zone_id": 170,
        "name": "Murray Hill",
        "role": "spillover",
        "weight": 0.2,
        "walk_note": "East toward Park / Lexington Ave (~5 min walk)",
        "walk_minutes": 5,
        "egress_share": 0.05,
        "fare_spillover_factor": 0.15,
    },
}

# 7:30 PM – 9:30 PM -> 9 fifteen-minute buckets (bin starts 19:30 .. 21:30, centered on 20:30 exit)
SLOTS = [
    f"{hour:02d}:{minute:02d}"
    for hour in range(19, 22)
    for minute in (0, 15, 30, 45)
    if (hour, minute) >= (19, 30) and (hour, minute) <= (21, 30)
]

EXIT_SLOT = "20:30"
EXIT_MINUTES = 20 * 60 + 30
REFERENCE_ATTENDANCE = 250
TRIPS_PER_ATTENDEE = 0.34  # ~42% rideshare mode share at ~1.25 riders/vehicle in Dec evening
# Share of total egress trips landing in each 15-min bucket relative to 8:30 PM exit
WAVE_WEIGHTS_BY_OFFSET: dict[int, float] = {
    -15: 0.10,
    0: 0.36,
    15: 0.30,
    30: 0.15,
    45: 0.06,
    60: 0.03,
}
# Localized curb-congestion fare pressure at reference 250 attendees (peak bucket = 18% lift in Zone 164)
PEAK_FARE_SURGE_AT_REF = 0.18
DRIVER_PAY_PASSTHROUGH = 0.74

COLUMNS = [
    "request_datetime",
    "pickup_datetime",
    "dropoff_datetime",
    "PULocationID",
    "trip_miles",
    "trip_time",
    "base_passenger_fare",
    "driver_pay",
]

# Cleaning thresholds aligned with src/processing/clean_tlc.py
MIN_TRIP_TIME_SEC = 60
MAX_TRIP_TIME_SEC = 14400
MIN_TRIP_MILES = 0.1
MAX_TRIP_MILES = 100.0
MAX_IMPLIED_SPEED_MPH = 75.0
MIN_BASE_FARE = 0.01


def _slot_to_minutes(slot: str) -> int:
    hh, mm = map(int, slot.split(":"))
    return hh * 60 + mm


def _format_clock(slot: str) -> str:
    hh, mm = map(int, slot.split(":"))
    suffix = "PM" if hh >= 12 else "AM"
    h12 = hh % 12 or 12
    return f"{h12}:{mm:02d} {suffix}"


def resolve_december_parquet() -> tuple[Path, str]:
    """Return local December TLC HVFHV parquet path and YYYY-MM label, downloading 2025-12 if missing."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for ym in ("2025-12", "2024-12"):
        candidate = RAW_DATA_DIR / f"fhvhv_tripdata_{ym}.parquet"
        if candidate.exists() and candidate.stat().st_size > 1_000_000:
            print(f"Using existing local TLC parquet: {candidate}")
            return candidate, ym

    for ym in ("2025-12", "2024-12"):
        filename = f"fhvhv_tripdata_{ym}.parquet"
        target_path = RAW_DATA_DIR / filename
        url = f"{TLC_BASE_URL}/{filename}"
        print(f"Downloading {url} -> {target_path} ...")
        response = requests.get(url, stream=True, timeout=60)
        if response.status_code in (403, 404):
            print(f"  {filename} unavailable on TLC CDN (HTTP {response.status_code}); trying fallback.")
            continue
        response.raise_for_status()
        tmp_path = target_path.with_suffix(".parquet.part")
        downloaded = 0
        with open(tmp_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
        tmp_path.replace(target_path)
        print(f"Downloaded {filename} ({downloaded / (1024 * 1024):.1f} MB)")
        return target_path, ym

    raise RuntimeError("Could not locate or download December 2025 or December 2024 TLC HVFHV parquet.")


def load_and_filter_midtown_mondays(parquet_path: Path, ym: str) -> tuple[pd.DataFrame, list[str]]:
    """Read target Midtown zones with PyArrow pushdown, clean, and filter to December Monday evenings."""
    year, month = map(int, ym.split("-"))
    month_start = pd.Timestamp(year=year, month=month, day=1)
    month_end = month_start + pd.offsets.MonthBegin(1)

    dataset = ds.dataset(parquet_path, format="parquet")
    available = set(dataset.schema.names)
    cols = [c for c in COLUMNS if c in available]
    predicate = ds.field("PULocationID").isin(TARGET_ZONES)

    print(f"Scanning {parquet_path.name} for zones {TARGET_ZONES}...")
    table = dataset.to_table(columns=cols, filter=predicate)
    df = table.to_pandas()
    print(f"  Loaded {len(df):,} raw Midtown trips")

    # Apply cleaning thresholds consistent with src/processing/clean_tlc.py
    df = df.drop_duplicates()
    pickup_ts = pd.to_datetime(df["pickup_datetime"], errors="coerce")
    dropoff_ts = pd.to_datetime(df["dropoff_datetime"], errors="coerce")
    if "request_datetime" in df.columns:
        anchor_ts = pd.to_datetime(df["request_datetime"], errors="coerce").fillna(pickup_ts)
    else:
        anchor_ts = pickup_ts

    valid = (
        anchor_ts.notna()
        & pickup_ts.notna()
        & dropoff_ts.notna()
        & (anchor_ts <= pickup_ts)
        & (pickup_ts < dropoff_ts)
        & (anchor_ts >= month_start)
        & (anchor_ts < month_end)
        & (df["trip_time"] >= MIN_TRIP_TIME_SEC)
        & (df["trip_time"] <= MAX_TRIP_TIME_SEC)
        & (df["trip_miles"] >= MIN_TRIP_MILES)
        & (df["trip_miles"] <= MAX_TRIP_MILES)
        & ((df["trip_miles"] / (df["trip_time"] / 3600.0)) <= MAX_IMPLIED_SPEED_MPH)
        & (df["base_passenger_fare"] >= MIN_BASE_FARE)
        & (df["driver_pay"] >= 0.0)
    )
    df = df.loc[valid].copy()
    df["anchor_ts"] = anchor_ts.loc[valid]
    print(f"  Retained {len(df):,} clean trips in {ym}")

    # Filter to Mondays (dayofweek == 0) in 7:30 PM – 9:30 PM window (9 x 15-min buckets)
    is_monday = df["anchor_ts"].dt.dayofweek == 0
    monday_df = df.loc[is_monday].copy()
    monday_dates = sorted(monday_df["anchor_ts"].dt.strftime("%Y-%m-%d").unique().tolist())

    bin_ts = monday_df["anchor_ts"].dt.floor("15min")
    monday_df["slot"] = bin_ts.dt.strftime("%H:%M")
    window_df = monday_df[monday_df["slot"].isin(SLOTS)].copy()
    print(f"  Filtered to {len(monday_dates)} Mondays ({', '.join(monday_dates)}), {len(window_df):,} evening trips (7:30–9:30 PM)")
    return window_df, monday_dates


def build_payload(window_df: pd.DataFrame, ym: str, monday_dates: list[str], source_file: str) -> dict[str, Any]:
    """Aggregate Monday evening baselines and precompute the 250-attendee Demo Night exit wave."""
    n_mondays = max(1, len(monday_dates))
    max_wave_weight = max(WAVE_WEIGHTS_BY_OFFSET.values())
    total_ref_trips = REFERENCE_ATTENDANCE * TRIPS_PER_ATTENDEE

    grouped = (
        window_df.groupby(["slot", "PULocationID"], as_index=False)
        .agg(
            total_trips=("base_passenger_fare", "size"),
            median_fare=("base_passenger_fare", "median"),
            median_driver_pay=("driver_pay", "median"),
        )
    )
    lookup: dict[tuple[str, int], dict[str, float | int]] = {}
    for row in grouped.itertuples(index=False):
        lookup[(str(row.slot), int(row.PULocationID))] = {
            "pickups": float(row.total_trips) / n_mondays,
            "median_fare": float(row.median_fare),
            "median_driver_pay": float(row.median_driver_pay),
            "sample_trips": int(row.total_trips),
        }

    buckets: list[dict[str, Any]] = []
    for slot in SLOTS:
        mins_since_exit = _slot_to_minutes(slot) - EXIT_MINUTES
        wave_weight = WAVE_WEIGHTS_BY_OFFSET.get(mins_since_exit, 0.0)
        wave_intensity = wave_weight / max_wave_weight if max_wave_weight > 0 else 0.0

        primary_stats = lookup.get((slot, PRIMARY_ZONE), {"pickups": 0.0, "median_fare": 0.0, "median_driver_pay": 0.0, "sample_trips": 0})
        primary_base_pickups = float(primary_stats["pickups"])
        primary_base_fare = float(primary_stats["median_fare"])
        primary_base_pay = float(primary_stats["median_driver_pay"])

        primary_delta_pickups = total_ref_trips * wave_weight * ZONE_META[PRIMARY_ZONE]["egress_share"]
        primary_fare_surge_pct = PEAK_FARE_SURGE_AT_REF * wave_intensity
        primary_sim_fare = primary_base_fare * (1.0 + primary_fare_surge_pct)
        primary_fare_delta = primary_sim_fare - primary_base_fare
        primary_sim_pay = primary_base_pay + primary_fare_delta * DRIVER_PAY_PASSTHROUGH

        zones_map: dict[str, Any] = {}
        weighted_base_pickups = 0.0
        weighted_sim_pickups = 0.0
        for zid in TARGET_ZONES:
            meta = ZONE_META[zid]
            weight = float(meta["weight"])
            z_stats = lookup.get((slot, zid), {"pickups": 0.0, "median_fare": 0.0, "median_driver_pay": 0.0, "sample_trips": 0})
            z_base_pickups = float(z_stats["pickups"])
            z_base_fare = float(z_stats["median_fare"])
            z_base_pay = float(z_stats["median_driver_pay"])

            z_delta_pickups = total_ref_trips * wave_weight * float(meta["egress_share"])
            z_sim_pickups = z_base_pickups + z_delta_pickups
            z_fare_surge_pct = PEAK_FARE_SURGE_AT_REF * wave_intensity * float(meta["fare_spillover_factor"])
            z_sim_fare = z_base_fare * (1.0 + z_fare_surge_pct)
            z_sim_pay = z_base_pay + (z_sim_fare - z_base_fare) * DRIVER_PAY_PASSTHROUGH

            weighted_base_pickups += z_base_pickups * weight
            weighted_sim_pickups += z_sim_pickups * weight

            zones_map[str(zid)] = {
                "weight": weight,
                "baseline_pickups": round(z_base_pickups, 1),
                "simulated_pickups_250": round(z_sim_pickups, 1),
                "delta_pickups_250": round(z_delta_pickups, 1),
                "baseline_median_fare": round(z_base_fare, 2),
                "simulated_median_fare_250": round(z_sim_fare, 2),
                "baseline_median_driver_pay": round(z_base_pay, 2),
                "simulated_median_driver_pay_250": round(z_sim_pay, 2),
                "sample_trips": int(z_stats["sample_trips"]),
            }

        buckets.append(
            {
                "slot": slot,
                "label": _format_clock(slot),
                "mins_since_exit": mins_since_exit,
                "wave_weight": wave_weight,
                "wave_intensity": round(wave_intensity, 4),
                "baseline_pickups": round(primary_base_pickups, 1),
                "simulated_pickups_250": round(primary_base_pickups + primary_delta_pickups, 1),
                "delta_pickups_250": round(primary_delta_pickups, 1),
                "catchment_weighted_baseline_pickups": round(weighted_base_pickups, 1),
                "catchment_weighted_simulated_pickups_250": round(weighted_sim_pickups, 1),
                "baseline_median_fare": round(primary_base_fare, 2),
                "simulated_median_fare_250": round(primary_sim_fare, 2),
                "baseline_median_driver_pay": round(primary_base_pay, 2),
                "simulated_median_driver_pay_250": round(primary_sim_pay, 2),
                "zones": zones_map,
            }
        )

    return {
        "meta": {
            "event_name": "CUNY Tech Prep Demo Night",
            "venue_name": "Empire State Building",
            "address": "350 Fifth Ave, New York, NY 10118",
            "primary_zone_id": PRIMARY_ZONE,
            "primary_zone_name": ZONE_META[PRIMARY_ZONE]["name"],
            "coordinates": {
                "lat": 40.7484,
                "lon": -73.9857,
            },
            "tlc_source_month": ym,
            "tlc_source_file": source_file,
            "monday_dates": monday_dates,
            "monday_count": n_mondays,
            "total_clean_evening_trips": int(len(window_df)),
            "window_label": "7:30 PM – 9:30 PM",
            "exit_slot": EXIT_SLOT,
            "exit_label": _format_clock(EXIT_SLOT),
            "badge": "DEMO NIGHT SPECIAL · Dec Monday Midtown TLC Baseline + Exit Simulation",
        },
        "simulation_model": {
            "reference_attendance": REFERENCE_ATTENDANCE,
            "min_attendance": 100,
            "max_attendance": 500,
            "step_attendance": 25,
            "trips_per_attendee": TRIPS_PER_ATTENDEE,
            "peak_fare_surge_at_ref": PEAK_FARE_SURGE_AT_REF,
            "driver_pay_passthrough": DRIVER_PAY_PASSTHROUGH,
        },
        "zones": [ZONE_META[zid] for zid in TARGET_ZONES],
        "buckets": buckets,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--delete-raw",
        action="store_true",
        help="Delete the downloaded raw December parquet after exporting JSON.",
    )
    args = parser.parse_args()

    parquet_path, ym = resolve_december_parquet()
    window_df, monday_dates = load_and_filter_midtown_mondays(parquet_path, ym)
    payload = build_payload(window_df, ym, monday_dates, parquet_path.name)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {args.output} ({args.output.stat().st_size:,} bytes)")

    peak = max(payload["buckets"], key=lambda b: b["simulated_pickups_250"])
    print(
        f"Zone 164 peak @ {peak['label']} ({peak['mins_since_exit']:+d}m): "
        f"pickups {peak['baseline_pickups']} -> {peak['simulated_pickups_250']} (+{peak['delta_pickups_250']}), "
        f"median fare ${peak['baseline_median_fare']:.2f} -> ${peak['simulated_median_fare_250']:.2f}, "
        f"median pay ${peak['baseline_median_driver_pay']:.2f} -> ${peak['simulated_median_driver_pay_250']:.2f}"
    )

    if args.delete_raw and parquet_path.exists():
        parquet_path.unlink()
        print(f"Deleted raw parquet: {parquet_path.name}")


if __name__ == "__main__":
    main()
