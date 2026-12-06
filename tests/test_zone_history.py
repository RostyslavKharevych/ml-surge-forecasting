import pandas as pd
import pytest
from scripts.export_zone_history import build_history, interim_manifest


def frames():
    return (pd.DataFrame([{'event_id':'test','venue_zone_id':93}]),
            pd.DataFrame([{'event_id':'test','time_bin':pd.Timestamp('2025-07-20 23:45:00'),'mins_since_end':0},
                          {'event_id':'test','time_bin':pd.Timestamp('2025-07-21 00:00:00'),'mins_since_end':15}]))


def test_counts_zero_missing_and_exclusive_interval(tmp_path):
    path = tmp_path/'trips.parquet'
    pd.DataFrame({'pickup_datetime':pd.to_datetime(['2025-07-20 23:45:00','2025-07-20 23:59:59','2025-07-21 00:00:00','2025-07-20 23:50:00']),
                  'PULocationID':[253,253,253,93]}).to_parquet(path)
    result = build_history([{'path':str(path),'month':'2025-07','zones':[253,93,57]}],*frames())
    buckets = result['events']['test']['buckets']
    assert buckets[0]['counts']=={'93':1,'253':2,'57':0}
    assert buckets[1]['counts']=={'93':0,'253':1,'57':0}
    missing = build_history([], *frames())['events']['test']['buckets']
    assert missing[0]['counts']=={'93':None,'253':None,'57':None}


def test_reject_duplicate_coverage(tmp_path):
    path=tmp_path/'trips.parquet'
    pd.DataFrame({'pickup_datetime':pd.to_datetime([]),'PULocationID':pd.Series(dtype=int)}).to_parquet(path)
    entry={'path':str(path),'month':'2025-07','zones':[253]}
    with pytest.raises(ValueError, match='double-count'):
        build_history([entry,entry],*frames())


def test_partial_zone_coverage(tmp_path):
    path=tmp_path/'trips.parquet'
    pd.DataFrame({'pickup_datetime':pd.to_datetime([]),'PULocationID':pd.Series(dtype=int)}).to_parquet(path)
    b=build_history([{'path':str(path),'month':'2025-07','zones':[253]}],*frames())['events']['test']['buckets'][0]
    assert b['counts']=={'93':None,'253':0,'57':None}


def test_interim_manifest_covers_configured_zones(tmp_path):
    for name in ['venue_trips_2025-02.parquet','venue_trips_2025-01.parquet','venue_trips_2024-12.parquet','cleaned_venue_trips_2025-01.parquet']:
        (tmp_path/name).touch()
    m = interim_manifest(tmp_path, zones=[93,253])
    assert m == [{'path':str(tmp_path/f'venue_trips_2025-0{i}.parquet'),'month':f'2025-0{i}','zones':[93,253]} for i in (1,2)]


def test_zone_fares_computed_per_zone_and_bucket(tmp_path):
    path = tmp_path / 'trips_with_fares.parquet'
    pd.DataFrame({
        'pickup_datetime': pd.to_datetime([
            '2025-07-20 23:45:00', '2025-07-20 23:50:00', '2025-07-20 23:52:00',
        ]),
        'PULocationID': [93, 93, 253],
        'base_passenger_fare': [30.0, 40.0, 22.5],
    }).to_parquet(path)
    result = build_history([{'path': str(path), 'month': '2025-07', 'zones': [253, 93, 57]}], *frames())
    buckets = result['events']['test']['buckets']
    assert buckets[0]['zone_fares'] == {'93': 35.0, '253': 22.5, '57': None}
    assert buckets[1]['zone_fares'] == {'93': None, '253': None, '57': None}
