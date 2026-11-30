"""One-time build of the small committed tables the API serves (backend-preparation rows 6, 7, 12),
so the API never reads the ignored data/processed/ files."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_DIR, VENUE_CONFIG
from src.features.baseline import affected_slots
from src.features.features import consolidate_demand_matrices
from src.features.modeling import chronological_split
from src.ingestion.weather import load_weather
from src.processing.events import is_holiday, load_events

ZONES = {venue: int(cfg["core_zone"]) for venue, cfg in VENUE_CONFIG.items()}
EVENT_COLUMNS = ["event_id", "venue_zone_id", "event_type", "event_start", "event_end", "end_time_basis",
                 "attendance", "is_weekend", "precipitation_mm", "temp_f"]


def event_rows(event_dataset, event_ids):
    """One row per listed Event: its fields, weekend at the bucket holding Event End, max rain
    and median temperature over the Prediction Window."""
    rows = event_dataset[event_dataset.event_id.isin(event_ids)]
    events = (rows[rows.minutes_since_end == 0].set_index("event_id")
              .drop(columns=["precipitation_mm", "temp_f"])
              .join(rows.groupby("event_id").agg(precipitation_mm=("precipitation_mm", "max"),
                                                 temp_f=("temp_f", "median")))
              .reset_index())
    events["venue_zone_id"] = events.venue.map(ZONES)
    return events[EVENT_COLUMNS].sort_values("event_id").reset_index(drop=True)


def typical_baseline(demand, events):
    """Median Weighted Demand per venue × weekday × 15-min clock slot over clean slots
    (not an Affected Slot, not a holiday)."""
    clean = demand[~affected_slots(demand, events) & ~is_holiday(demand.timestamp_15m)]
    ts = clean.timestamp_15m
    table = (clean.groupby([clean.venue.map(ZONES).rename("venue_zone_id"), ts.dt.day_of_week.rename("day_of_week"),
                            ts.dt.strftime("%H:%M").rename("slot")])
             .weighted_demand.median().rename("y_baseline").reset_index())
    expected = len(ZONES) * 7 * 96
    if len(table) != expected or table.y_baseline.isna().any():
        raise ValueError(f"typical baseline needs {expected} complete slots, got {len(table)}")
    return table


def temp_defaults(split_rows, weather):
    """Median Venue Weather temp_f per venue × calendar month, over the training split's time range.
    Archive buckets rather than training Event rows: Citi Field has no training Events Nov–Feb."""
    train = split_rows[split_rows.split == "train"].time_bin
    window = weather[weather.timestamp_15m.between(train.min(), train.max())]
    medians = window.groupby([window.venue.map(ZONES), window.timestamp_15m.dt.month]).temp_f.median()
    defaults = {str(zone): {str(month): float(medians[(zone, month)]) for month in range(1, 13)}
                for zone in ZONES.values()}
    return {"temp_f": defaults}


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/artifacts"))
    build(parser.parse_args().output)


if __name__ == "__main__":
    main()
