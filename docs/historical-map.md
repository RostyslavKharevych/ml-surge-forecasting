# Historical pickup map

Event explorer uses static files in `frontend/public/maps/`, deployable with Vercel. No new API endpoint is required. The map is observed TLC pickups, not predictions. Only configured core/spillover zones appear. Each interval is [start, start + 15 minutes), using the prediction artifact's time_bin. Counts use pickup_datetime, are unweighted, and therefore differ from the chart's weighted request-time demand. Colors share one maximum across the selected event; gray means unavailable, green zero means explicitly covered.

## Populate counts

The current export is populated from the six official NYC TLC FHVHV monthly files for July–December 2025, downloaded from `https://d37ci6vzurychx.cloudfront.net/trip-data/`. The raw files and coverage manifest are local and ignored under `data/raw/tlc/2025/`. It covers all 98 displayed events, 784 intervals, and 4,248 zone counts without missing values. Nine venue-month sample intervals were independently checked against raw-file filters. Do not declare a month/zone covered if its file is partial.

Create a local JSON manifest, e.g.:

```json
[{"path":"data/raw/tlc/fhvhv_tripdata_2025-07.parquet","month":"2025-07","zones":[189,49,61,62,97,181,190,253,93]}]
```

From repository root run:

```sh
.venv312/bin/python -m scripts.export_zone_history --manifest data/raw/tlc/2025/map-manifest.json
```

`python -m scripts.run_pipeline` runs this step with `--from-interim` instead: it builds the manifest from `data/interim/venue_trips_2025-*.parquet`, which `src.ingestion.tlc` filters by zone only, so each file is complete for every configured zone. No raw download is needed; the output matches the raw-file export. Interim files are cached, so delete `data/interim/venue_trips_*.parquet` after changing the zone config; otherwise new zones are declared covered and read as 0 instead of null.

One manifest entry declares full monthly coverage of its listed zones. The exporter streams batches, filters by month/zone, counts records without spatial weights, and rejects duplicate month/zone entries. Missing month/zone coverage is null; covered empty intervals are zero. Source names and coverage declarations are recorded in history.json. Counts are recorded source trips, not additional application of model-pipeline cleaning rules.

Commit the resulting `frontend/public/maps/history.json` and redeploy. To create missing-data windows only, omit --manifest. The source trip data should stay local/ignored. No large file is loaded in the browser.

## Boundaries

`taxi-zones.geojson` is the nine configured zones extracted from NYC Open Data's Taxi Zones dataset `8meu-9t5y` (downloaded 2026-11-30). It retains the official MultiPolygon geometry. `venues.json` is generated from src/config.py. Regenerate these if the project's zone configuration changes. The SVG uses a locally scaled longitude/latitude projection, includes polygon holes, and plots the configured venue coordinates as stars. Hover, focus or tap zones to inspect the linked count table.
