import pandas as pd
import pytest
from scripts.export_zone_history import build_history


def frames():
    return (pd.DataFrame([{'event_id':'test','venue_zone_id':253}]),
            pd.DataFrame([{'event_id':'test','time_bin':pd.Timestamp('2025-07-20 23:45:00'),'mins_since_end':0},
                          {'event_id':'test','time_bin':pd.Timestamp('2025-07-21 00:00:00'),'mins_since_end':15}]))


def test_counts_zero_missing_and_exclusive_interval(tmp_path):
    path = tmp_path/'trips.parquet'
    pd.DataFrame({'pickup_datetime':pd.to_datetime(['2025-07-20 23:45:00','2025-07-20 23:59:59','2025-07-21 00:00:00','2025-07-20 23:50:00']),
                  'PULocationID':[253,253,253,93]}).to_parquet(path)
    result = build_history([{'path':str(path),'month':'2025-07','zones':[253,93]}],*frames())
    buckets = result['events']['test']['buckets']
    assert buckets[0]['counts']=={'253':2,'93':1}
    assert buckets[1]['counts']=={'253':1,'93':0}
    missing = build_history([], *frames())['events']['test']['buckets']
    assert missing[0]['counts']=={'253':None,'93':None}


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
    assert b['counts']=={'253':0,'93':None}
