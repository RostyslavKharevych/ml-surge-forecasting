"""Guard showcase fidelity: selection may change, recorded outcomes/predictions may not."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scripts import export_showcase_week as export

ROOT = Path(__file__).resolve().parents[1]
SELECTED = {'BARCLAYS_20250927_1900', 'CITI_FIELD_20250916_1910'}


def test_displayed_examples_match_artifacts():
    payload = json.loads(export.DEFAULT_OUTPUT.read_text())
    assert [sc['event']['event_id'] for sc in payload['showcases']] == [
        'BARCLAYS_20250927_1900', 'BARCLAYS_20241218_1900', 'CITI_FIELD_20250916_1910']
    assert payload['default_key'] == payload['showcases'][0]['key']
    predictions = pd.read_parquet(ROOT/'data/artifacts/predictions_2025.parquet')
    history = json.loads((ROOT/'frontend/public/maps/history.json').read_text())
    for sc in payload['showcases']:
        if sc['event']['event_id'] not in SELECTED:
            continue
        assert sc['is_holdout_2025']
        series = pd.DataFrame(sc['series'])
        assert len(series) == 96 and series.ts.is_unique
        series['time_bin'] = pd.to_datetime(series.ts)
        event = predictions[predictions.event_id.eq(sc['event']['event_id'])]
        # A 24-hour showcase deliberately ends at midnight, including a partial late-night window.
        merged = series.merge(event, on='time_bin', validate='1:1')
        assert merged.shape[0] == series.predicted.notna().sum()
        for actual, saved in [('weighted_demand','y_actual'), ('avg_fare','fare_actual'),
                              ('avg_driver_pay','pay_actual'), ('predicted','y_total_pred'),
                              ('fare_predicted','fare_total_pred'), ('pay_predicted','pay_total_pred')]:
            np.testing.assert_allclose(merged[actual], merged[saved], atol=.00501, rtol=0)
        buckets = history['events'][sc['event']['event_id']]['buckets']
        assert len(buckets) == 8
        assert all(v is not None for b in buckets for v in b['counts'].values())


def test_selective_rebuild_preserves_unselected_example(tmp_path):
    path = tmp_path/'showcase.json'
    original = json.loads(export.DEFAULT_OUTPUT.read_text())
    path.write_text(json.dumps(original))
    replacement = dict(original['showcases'][0], label='Rebuilt example')
    with patch.object(export,'load_events_catalog',return_value=pd.DataFrame()), \
         patch.object(export,'load_bundle',return_value={}), \
         patch.object(export,'build_single_day_showcase',return_value=replacement) as build:
        export.export_showcase(path, ['BARCLAYS_20250927_1900'])
    updated=json.loads(path.read_text())
    assert updated['showcases'][0] == replacement
    assert updated['showcases'][1:] == original['showcases'][1:]
    assert build.call_count == 1
