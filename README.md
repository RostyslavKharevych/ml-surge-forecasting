# SurgeEgress: ML Surge Forecasting

## Overview

SurgeEgress predicts the increase in rideshare pickups after large events in New York City.

Concerts and games end at a known time. Many people leave the venue at the same time. Uber and Lyft pickups near the venue then increase quickly. This project measures that increase and predicts it.

The project examines two venues:

* **Barclays Center**, Brooklyn (TLC zone `181`)
* **Citi Field**, Queens (TLC zone `93`)

The model predicts the **surge delta** for each 15-minute interval, from 30 minutes before the event ends to 90 minutes after:

$$\Delta y_t = y_t - y_{\text{baseline}}(t)$$

* $y_t$ is the pickup demand near the venue in that interval.
* $y_{\text{baseline}}(t)$ is the usual demand at the same time on a weekday with no event. It is the median of the 4 most recent weeks without an event or a holiday.

The data sources are NYC TLC high-volume trip records (2024–2025), event schedules, and Open-Meteo weather. The dataset has 493 events. LightGBM is the primary model. Ridge, XGBoost, and a median baseline are comparison models. A FastAPI backend serves the predictions. A Next.js dashboard shows them to riders and drivers.

## Demo

[![SurgeEgress demo](https://img.youtube.com/vi/D6NK2OC2yLM/maxresdefault.jpg)](https://youtu.be/D6NK2OC2yLM)

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=for-the-badge)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-000000?style=for-the-badge&logo=nextdotjs&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white)
![Leaflet](https://img.shields.io/badge/Leaflet-199900?style=for-the-badge&logo=leaflet&logoColor=white)
![Vercel](https://img.shields.io/badge/Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)

## Getting Started

You need Python 3 and Node.js 20.9 or later.

### 1. Install the Python packages

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start the API

The trained model and serving tables are in `data/artifacts/`. You do not need to run the pipeline first.

```bash
uvicorn src.api:app --reload
```

The API docs are at `http://127.0.0.1:8000/docs`.

### 3. Start the dashboard

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`.

### 4. Run the tests

```bash
python -m pytest -q
```

### Optional: rebuild everything

This command downloads the raw data, trains the models, and writes new artifacts. It takes a long time.

```bash
python -m scripts.run_pipeline
```

To rebuild from local data only (no downloads):

```bash
python -m scripts.run_pipeline --skip-tlc --skip-scrape
```

For more detail, read [modeling-preparation.md](docs/modeling-preparation.md), [backend-guide.md](docs/backend-guide.md), and [CONTRACTS.md](CONTRACTS.md).

## Repository Structure

```text
ml-surge-forecasting/
├── CONTRACTS.md                  # Locked handoff schemas (Steps 1-4)
├── scripts/
│   ├── run_pipeline.py           # One-command full rebuild (data → models → artifacts → map)
│   └── dev/                      # Diagnostic inspection scripts
├── data/
│   └── artifacts/                # Contract 2 model, holdout predictions, metrics, metadata & API tables
├── src/
│   ├── config.py                 # Canonical zones, weights, paths, timestamp anchors
│   ├── api.py                    # FastAPI Contract 3 endpoints (/events, /demands, /simulate)
│   ├── ingestion/
│   │   ├── tlc.py                # Monthly 2024-2025 TLC HVFHV downloader + PyArrow pushdown
│   │   ├── weather.py            # Open-Meteo hourly archive -> 15-min buckets
│   │   ├── citi_field_ingest.py  # 2024-2025 Mets games (MLB Stats API) + concerts
│   │   ├── barclays_discovery.py # Barclays Center event URL discovery
│   │   ├── barclays_ingest.py    # Barclays Center event scraper
│   │   ├── box_scores.py         # ESPN NBA/WNBA/NCAAM/WCBB buzzer ends & attendance
│   │   └── tour_boxscores.py     # Wikipedia + Touring Data concert attendance
│   ├── processing/
│   │   ├── clean_tlc.py          # Telematics/economic hygiene & timestamp fallback
│   │   ├── calibration.py        # Empirical category end-time calibration
│   │   └── events.py             # Dual-venue Event compiler & holiday flag helpers
│   ├── features/
│   │   ├── features.py           # Continuous 15-min grid, spatial weighting, lags
│   │   ├── baseline.py           # Clean-week baseline & surge_delta target
│   │   ├── dataset.py            # Grouped 65/15/20 split -> event & model datasets
│   │   └── modeling.py           # Advance-curve features & training-fitted preprocessing
│   └── models/
│       ├── train.py              # Step 2: Ridge, LightGBM, XGBoost training
│       ├── evaluate.py           # RMSE, MAE, R², peak errors & rolling persistence
│       ├── holdout.py            # Frozen test evaluation, TreeSHAP & surge curve plots
│       ├── diagnostics.py        # Chronological cross-venue transfer & error analysis
│       ├── export.py             # Contract 2 artifact generation & verification
│       ├── serving_artifacts.py  # One-time build of the API's events, baseline & defaults tables
│       ├── simulate.py           # /simulate scenario -> 8-bucket curve (validation, defaults, warnings)
│       └── inference.py          # Serialized preprocessing & complete event surge curves
├── frontend/                     # Next.js dashboard (Vercel deployment root)
├── notebooks/                    # Exploratory & verification notebooks
├── tests/                        # Unit tests & offline HTML/JSON fixtures
└── docs/
    ├── PRD.md                    # Project requirements & validation strategy
    ├── GUIDE.md                  # Step-by-step execution walkthrough
    ├── barclays_scraper.md       # Barclays crawler manual & audit notes
    ├── merge-pipeline-summary.md # Event-ridership merge decisions
    ├── modeling-preparation.md   # Modeling results, reproduction & backend handoff
    ├── backend-preparation.md    # Backend API decisions & rationale
    ├── backend-guide.md          # How the API works, how to run it, frontend handoff
    ├── historical-map.md         # Historical surge map build
    └── showcase-examples.md      # Dashboard showcase events
```

## Team

* [Jacky Ye](https://github.com/JackyYe23)
* [Rostyslav Kharevych](https://github.com/RostyslavKharevych)
* [Rajit Ahmed](https://github.com/rajitahmed)
* [Thiri Myat Noe](https://github.com/thirimyatnoe-dev)

## License

This project uses the [MIT License](LICENSE).
