"""Export small static event-window pickup counts from complete monthly TLC files.

Manifest: [{"path":"/path/month.parquet", "month":"2025-07",
            "zones":[189,49,61,62,97,181,190,253,93]}]
Only declare a zone if the file contains ALL its trips for that month.
--from-interim builds this manifest from data/interim/venue_trips_2025-*.parquet,
which src.ingestion.tlc filters by zone only, so each is complete for every configured zone.
Interim files are cached: delete them after changing zones, or new zones read as 0, not null.
Counts use pickup_datetime (not request time) and are unweighted recorded trips.
Missing coverage stays null; zero means covered but no recorded pickups.
"""
import argparse
import json
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
from src.config import ALL_INGESTION_ZONES, INTERIM_DATA_DIR, PROJECT_ROOT, VENUE_CONFIG


def interim_manifest(interim_dir=INTERIM_DATA_DIR, zones=ALL_INGESTION_ZONES):
    return [{'path':str(path), 'month':path.stem.removeprefix('venue_trips_'), 'zones':sorted(zones)}
            for path in sorted(interim_dir.glob('venue_trips_2025-*.parquet'))]


def build_history(manifest, events, predictions):
    counts = {}
    coverage = set()
    sources = []
    for entry in manifest:
        month = str(pd.Period(entry['month'], freq='M'))
        month_start = pd.Timestamp(month + '-01')
        month_end = month_start + pd.offsets.MonthBegin(1)
        zones = set(map(int, entry['zones']))
        keys = {(month, zone) for zone in zones}
        if coverage & keys:
            raise ValueError('Overlapping month/zone coverage would double-count trips')
        path = Path(entry['path'])
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(columns=['pickup_datetime', 'PULocationID'], batch_size=250_000):
            frame = batch.to_pandas()
            ts = pd.to_datetime(frame.pickup_datetime, errors='coerce')
            keep = ts.notna() & frame.PULocationID.isin(zones) & (ts >= month_start) & (ts < month_end)
            frame = frame.loc[keep].copy()
            frame['time_bin'] = ts.loc[keep].dt.floor('15min')
            for (time, zone), count in frame.groupby(['time_bin', 'PULocationID']).size().items():
                key = (time, int(zone))
                counts[key] = counts.get(key, 0) + int(count)
        coverage.update(keys)
        sources.append({'file': path.name, 'month': month, 'zones': sorted(zones)})
    configs = {v['core_zone']: v for v in VENUE_CONFIG.values()}
    output = {}
    for event in events.itertuples():
        cfg = configs[event.venue_zone_id]
        zones = [cfg['core_zone'], *cfg['spillover_zones']]
        buckets = []
        for row in predictions[predictions.event_id.eq(event.event_id)].sort_values('mins_since_end').itertuples():
            start = pd.Timestamp(row.time_bin)
            if start != start.floor('15min'):
                raise ValueError('Prediction time_bin must align to 15-minute grid')
            buckets.append({'time_bin':start.isoformat(), 'mins_since_end':int(row.mins_since_end),
                'counts':{str(z): counts.get((start,z),0) if (start.strftime('%Y-%m'),z) in coverage else None for z in zones}})
        output[event.event_id] = {'venue_zone_id':int(event.venue_zone_id), 'buckets':buckets}
    return {'timestamp_basis':'pickup_datetime', 'measure':'unweighted recorded pickups', 'sources':sources, 'events':output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--manifest', type=Path, help='Complete monthly file/zone coverage manifest; omit for missing-data export')
    source.add_argument('--from-interim', action='store_true', help='Build the manifest from interim 2025 venue trip files')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT/'frontend/public/maps/history.json')
    args = parser.parse_args()
    if args.from_interim:
        manifest = interim_manifest()
        if not manifest:
            raise SystemExit(f'No venue_trips_2025-*.parquet in {INTERIM_DATA_DIR}; run src.ingestion.tlc first')
    else:
        manifest = json.loads(args.manifest.read_text()) if args.manifest else []
    artifacts = PROJECT_ROOT/'data/artifacts'
    result = build_history(manifest, pd.read_parquet(artifacts/'events_2025.parquet'), pd.read_parquet(artifacts/'predictions_2025.parquet'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(',',':'), allow_nan=False))
    print(f"Exported {len(result['events'])} event windows from {len(manifest)} source files to {args.output}")

if __name__ == '__main__':
    main()
