# Backend guide

This guide tells you how the backend API works and how to run it.
It uses ASD-STE100 Simplified Technical English.
For the reasons behind each decision, read [backend-preparation.md](backend-preparation.md).
For the exact JSON fields, read Contract 3 in [CONTRACTS.md](../CONTRACTS.md).

## Part 1: How the backend works

### What the backend does

The backend is a FastAPI web service.
It gives the frontend rideshare demand curves for events at two venues:

| Venue | `venue_zone_id` |
|---|---|
| Barclays Center | `189` |
| Citi Field | `253` |

Each curve has 8 buckets. Each bucket is 15 minutes.
The first bucket starts 30 minutes before the event end.
The last bucket starts 75 minutes after the event end and stops at +90.
The field `mins_since_end` gives the start of each bucket: −30, −15, 0, 15, 30, 45, 60, 75.

Each bucket has three demand values:

- `baseline` is the usual number of pickups at that time when there is no event.
- `predicted` is the number of pickups that the model predicts.
- `surge_predicted` is `predicted` minus `baseline`. It is the extra demand that the event causes.

### The files

| File | What it does |
|---|---|
| `src/api.py` | Defines the endpoints. It loads the data and sends the requests to `simulate.py`. It has no model logic. |
| `src/models/simulate.py` | Changes a what-if scenario into model inputs. It checks the inputs, fills the defaults and gives warnings. |
| `src/models/inference.py` | Runs the trained LightGBM model on the 8 buckets. |
| `src/models/serving_artifacts.py` | Builds the small data tables that the API uses. You run it one time only. |
| `data/artifacts/` | Contains the trained model and the data tables. These files are in Git. |

### What happens when the API starts

1. The API reads `events_2025.parquet`. This file has the 98 test events from July to December 2025.
2. The API reads `predictions_2025.parquet`. This file has the model predictions for those 98 events.
3. The API reads `model.joblib`, `typical_baseline.parquet` and `simulate_defaults.json`.
4. The API keeps all of this data in memory. There is no database.

The model did not see the 98 test events during training.
Thus, the predictions for these events are an honest test of the model.

### The endpoints

| Endpoint | What it gives |
|---|---|
| `GET /events` | The list of the 98 test events. You can filter by `venue_zone_id`, `event_type`, `date_from` and `date_to`. |
| `GET /demands/{event_id}` | The 8-bucket curve for one test event. It has the real demand (`actual`, `surge_actual`) and the predicted demand. An unknown `event_id` gives error 404. |
| `GET /simulate/options` | The allowed event types for each venue and the allowed rain levels. Use it to fill the frontend dropdowns. |
| `POST /simulate` | A predicted curve for a what-if event that you describe. |

### How `/simulate` works

1. The frontend sends a scenario. Three fields are necessary: `venue_zone_id`, `event_type` and `estimated_event_end`.
2. `estimated_event_end` is a date and time in New York local time, with no time zone. Example: `"2026-07-18T22:30:00"`.
3. Three fields are optional: `attendance`, `rain` and `temp_f`.
4. The API checks the inputs. If an input is not correct, the API gives error 422 and a message.
5. The API fills each missing optional field with a default value:
   - `attendance`: no value. The model knows how to work without attendance.
   - `rain`: `none`.
   - `temp_f`: the usual temperature for that venue and month.
6. The API changes `rain` to millimetres per hour: `none` = 0, `light` = 0.5, `heavy` = 3.7.
7. The model predicts `surge_predicted` for each of the 8 buckets.
8. The API adds the typical `baseline` for that venue, weekday and time of day. The result is `predicted`.
9. The API sends the curve back. It also sends:
   - `is_weekend`: `1` for Friday to Sunday, else `0`.
   - `precipitation_mm`: the rain value that the model used.
   - `defaults_used`: the fields that the API filled.
   - `warnings`: possible problems with the result.

The `/simulate` baseline is a typical value. It is not the real baseline for that date.

### Input rules for `/simulate`

| Field | Rule |
|---|---|
| `event_type` at `189` | `basketball`, `concert`, `family_show`, `circus` or `comedy` |
| `event_type` at `253` | `baseball` or `concert` |
| `attendance` | A whole number from 1 to the venue capacity (Barclays 19,000, Citi Field 42,000) |
| `rain` | `none`, `light` or `heavy` |
| `temp_f` | A number from 0 to 105 |
| Other fields | Not permitted. A misspelt field name gives error 422. |

Do not send numbers as text. For example, `"17000"` gives error 422. Send `17000`.

### Warnings

A warning does not stop the request. It tells the user to be careful with the result.

| Warning | Cause |
|---|---|
| `low_data_event_type` | The model has little data for this venue and event type (Citi Field concert). |
| `temp_outside_training` | `temp_f` is outside 12.6 to 92.1 °F, the range in the training data. |
| `school_holidays_unknown` | The event ends after 2025. The project has no NYC school holiday list after 2025. |

### Limits

- Predictions are for the full venue area. They are not for each zone. Thus, a zone-by-zone map is not possible.
- `/events` and `/demands` have data only for July to December 2025.
- "Heavy" rain predictions use little data, because few events occurred in heavy rain.

## Part 2: Run it

Do all steps from the root folder of the project.

### Step 1: Install (one time)

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2: Run the tests

```bash
python -m pytest -q tests/test_api.py tests/test_simulate.py tests/test_serving_artifacts.py
```

Make sure that all tests pass.

### Step 3: Start the API

```bash
uvicorn src.api:app --reload
```

The API starts at `http://127.0.0.1:8000`. Keep this terminal open.

### Step 4: See the results

1. Open `http://127.0.0.1:8000/docs` in a web browser.
2. Select an endpoint.
3. Select **Try it out**.
4. Type the inputs.
5. Select **Execute**. The response shows below the button.

You can also use a terminal. On Windows, type `curl.exe`, not `curl`.

```bash
curl "http://127.0.0.1:8000/events?venue_zone_id=253"
curl "http://127.0.0.1:8000/demands/BARCLAYS_20250720_1230"
curl "http://127.0.0.1:8000/simulate/options"
curl -X POST "http://127.0.0.1:8000/simulate" -H "Content-Type: application/json" -d "{\"venue_zone_id\": 253, \"event_type\": \"concert\", \"estimated_event_end\": \"2026-07-18T22:30:00\"}"
```

Example `/simulate` response (2 of the 8 buckets are shown):

```json
{
  "buckets": [
    {"mins_since_end": -30, "time_bin": "2026-07-18T22:00:00", "baseline": 9.0, "predicted": 26.7, "surge_predicted": 17.7},
    {"mins_since_end": -15, "time_bin": "2026-07-18T22:15:00", "baseline": 9.0, "predicted": 31.2, "surge_predicted": 22.2}
  ],
  "is_weekend": 1,
  "precipitation_mm": 0.0,
  "defaults_used": ["attendance", "rain", "temp_f"],
  "warnings": ["low_data_event_type", "school_holidays_unknown"]
}
```

### Step 5 (optional): Build the data tables again

Do this step only if the model or the dataset changes.
This step needs the full dataset in `data/processed/`. To make it, read [GUIDE.md](GUIDE.md).

```bash
python -m src.models.serving_artifacts
```

This command writes `events_2025.parquet`, `typical_baseline.parquet` and `simulate_defaults.json` in `data/artifacts/`.

## Part 3: Notes for the frontend

1. Call `GET /simulate/options` one time. Use the result to fill the venue, event type and rain dropdowns.
2. Call `GET /events` to show the list of real events.
3. When the user selects an event, call `GET /demands/{event_id}`. Draw `baseline`, `actual` and `predicted` against `mins_since_end`.
4. For a what-if event, call `POST /simulate`. Draw `baseline` and `predicted`.
5. Show each item in `warnings` to the user.
6. Show the items in `defaults_used`, so that the user knows which values the API filled.
7. If the API gives error 422, show the `detail` message to the user.
8. For an animation, step through the 8 buckets in `mins_since_end` order.
