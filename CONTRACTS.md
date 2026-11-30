# SurgeEgress — Locked Handoff Contracts

This document defines the three locked interfaces enabling parallel execution across Data Engineering (Person 1), Modeling (Person 2), Backend API (Person 3), and Frontend Demo (Person 4). Do not alter column names, types, or endpoint shapes without team sign-off.

---

## Contract 1: Person 1 -> Person 2 (`data/processed/model_dataset.parquet`)

Upstream intermediate event–ridership dataset (`src/features/dataset.py`) writes `data/processed/event_dataset.parquet`. The modeling handoff table `data/processed/model_dataset.parquet` guarantees these exact columns and types:

| Column | Type | Description |
| :--- | :--- | :--- |
| `event_id` | `str` | Unique event identifier (e.g., `CITI_FIELD_20240712_1910`, `BARCLAYS_20240322_1715`) |
| `venue_zone_id` | `int` | Primary TLC Taxi Zone ID (`253` for Citi Field, `189` for Barclays Center) |
| `time_bin` | `datetime64` | Start timestamp of the 15-minute bucket (naive `America/New_York`) |
| `mins_since_end` | `int` | Bucket start offset in minutes from the bucket holding `event_end` (`-30` through `+75`; 8 buckets covering `event_end - 30` to `event_end + 90`) |
| `event_type` | `str` | Event category (`baseball`, `basketball`, `concert`, etc.) |
| `attendance_est` | `Int64` | Verified or estimated event attendance (nullable when unreported) |
| `precipitation_mm` | `float` | Hourly rainfall accumulation (`mm`) from Open-Meteo |
| `temp_f` | `float` | Outdoor ambient temperature (`°F`) |
| `y_actual` | `float` | Observed spatially weighted pickup demand in the bucket |
| `y_baseline` | `float` | Counterfactual non-event, non-holiday historical median pickup count |
| `surge_delta` | `float` | Target variable ($\Delta y_t = y_{\text{actual}} - y_{\text{baseline}}$) |

---

## Contract 2: Person 2 -> Person 3 & 4 (`data/artifacts/`)

All model outputs consumed by the API and dashboard live under `data/artifacts/`:

1. **`data/artifacts/model.joblib`**
   - Serialized trained LightGBM regressor paired with the exact ordered `feature_names` list expected at inference time.
2. **`data/artifacts/predictions_2025.parquet`**
   - Holdout predictions with required columns:
     - `event_id`, `time_bin`, `mins_since_end`, `y_actual`, `y_baseline`, `surge_delta_actual`, `surge_delta_pred`, `y_total_pred`
3. **`data/artifacts/metrics.json`**
   - Evaluation summary JSON with required keys:
     - `baseline_rmse`, `ridge_rmse`, `lgbm_rmse`, `rmse_reduction_pct`, `top_features`

---

## Contract 3: Person 3 <-> Person 4 (FastAPI JSON)

The FastAPI service (`src/api.py`) exposes these JSON endpoints consumed by the Next.js dashboard (`frontend/`). Every curve has 8 buckets, `mins_since_end` `-30` to `+75`, covering up to `+90`. Rationale: [docs/backend-preparation.md](docs/backend-preparation.md).

1. **`GET /events`**
   - Returns the 98 held-out 2025 test events (filterable by venue, event type, and date), each with:
     - `event_id`, `venue_zone_id`, `event_type`, `event_start`, `event_end`, `end_time_basis`, `attendance`, `is_weekend`, `precipitation_mm`, `temp_f`
2. **`GET /demands/{event_id}`**
   - Returns the 8-bucket egress curve for a listed `event_id` (`404` otherwise), where each bucket includes:
     - `mins_since_end`, `time_bin`, `baseline`, `actual`, `predicted` (totals), `surge_actual`, `surge_predicted`
3. **`POST /simulate`**
   - Accepts scenario inputs:
     - Required: `venue_zone_id` (`189` | `253`), `event_type` (allowed per venue, see `GET /simulate/options`), `estimated_event_end` (naive `America/New_York` datetime)
     - Optional: `attendance` (default: none), `rain` (`none` | `light` | `heavy`, default `none`), `temp_f` (default: venue–month median)
   - Returns the 8-bucket predicted curve (`mins_since_end`, `time_bin`, `baseline`, `predicted`, `surge_predicted`; `baseline` is a typical venue–weekday–slot value) plus `is_weekend`, `precipitation_mm`, `defaults_used`, `warnings`.
   - Disallowed venue/type pairs, `attendance` outside 1 … venue capacity, or `temp_f` outside 0 … 105 return `422`.
4. **`GET /simulate/options`**
   - Returns the allowed `event_type` values per venue and the `rain` levels, for building the demo's inputs.
