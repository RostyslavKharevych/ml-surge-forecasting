import math
import unittest

import pandas as pd

from src.features.modeling import BUCKETS
from src.models.serving_artifacts import event_rows, temp_defaults, typical_baseline


def demand(venue, start="2024-01-01", end="2024-01-31 23:45", value=10.0):
    grid = pd.date_range(start, end, freq="15min")
    return pd.DataFrame({"venue": venue, "timestamp_15m": grid, "weighted_demand": value})


class TypicalBaselineTests(unittest.TestCase):
    def test_median_per_venue_weekday_slot_skips_affected_slots_and_holidays(self):
        grid = pd.concat([demand("barclays"), demand("citi_field", value=5.0)], ignore_index=True)
        # Mondays: 01-01 New Year's and 01-15 MLK are holidays, 01-08 has a held Event; only
        # 01-22 and 01-29 are clean, so the 1000 spikes win the median if anything leaks in.
        spikes = (grid.venue == "barclays") & grid.timestamp_15m.isin(
            pd.to_datetime(["2024-01-01 19:00", "2024-01-08 19:00", "2024-01-15 19:00"]))
        grid.loc[spikes, "weighted_demand"] = 1000.0
        events = pd.DataFrame([dict(venue="barclays", event_status="held",
                                    event_start=pd.Timestamp("2024-01-08 19:00"),
                                    event_end=pd.Timestamp("2024-01-08 21:00"))])
        table = typical_baseline(grid, events)

        self.assertEqual(len(table), 2 * 7 * 96)
        self.assertFalse(table.y_baseline.isna().any())
        self.assertEqual(list(table.columns), ["venue_zone_id", "day_of_week", "slot", "y_baseline"])
        monday_7pm = table.set_index(["venue_zone_id", "day_of_week", "slot"]).y_baseline
        self.assertEqual(monday_7pm[(189, 0, "19:00")], 10.0)
        self.assertEqual(monday_7pm[(253, 0, "19:00")], 5.0)


class EventRowsTests(unittest.TestCase):
    def test_one_row_per_listed_event_with_window_weather(self):
        rows = pd.DataFrame({
            "event_id": "BARCLAYS_20250301_1930", "venue": "barclays", "event_type": "concert",
            "event_start": pd.Timestamp("2025-03-01 19:30"), "event_end": pd.Timestamp("2025-03-01 22:00"),
            "end_time_basis": "box_score", "attendance": pd.array([15000] * 8, dtype="Int64"),
            "minutes_since_end": list(BUCKETS), "is_weekend": [1] * 8,
            "precipitation_mm": [0, 0, 2.5, 0, 0, 0, 0, 0.0], "temp_f": [40, 41, 42, 43, 44, 45, 46, 47.0]})
        other = rows.assign(event_id="BARCLAYS_20240301_1930")
        events = event_rows(pd.concat([rows, other]), {"BARCLAYS_20250301_1930"})

        self.assertEqual(len(events), 1)
        e = events.iloc[0]
        self.assertEqual(e.venue_zone_id, 189)
        self.assertEqual(e.precipitation_mm, 2.5)
        self.assertEqual(e.temp_f, 43.5)
        self.assertEqual(e.is_weekend, 1)


class TempDefaultsTests(unittest.TestCase):
    def test_monthly_median_within_training_window_only(self):
        hours = pd.date_range("2024-01-01", "2024-12-31 23:00", freq="h")
        weather = pd.concat([pd.DataFrame({"venue": venue, "timestamp_15m": hours,
                                           "temp_f": hours.month * 1.0 + offset})
                             for venue, offset in [("barclays", 0), ("citi_field", 100)]])
        late = weather.timestamp_15m >= "2024-12-15"
        weather.loc[late, "temp_f"] = -999.0  # after the training window
        split = pd.DataFrame({"time_bin": pd.to_datetime(["2024-01-01 00:00", "2024-12-14 23:00", "2024-12-20 00:00"]),
                              "split": ["train", "train", "test"]})
        defaults = temp_defaults(split, weather)

        values = [v for months in defaults["temp_f"].values() for v in months.values()]
        self.assertEqual(len(values), 24)
        self.assertTrue(all(math.isfinite(v) for v in values))
        self.assertEqual(defaults["temp_f"]["189"]["12"], 12.0)
        self.assertEqual(defaults["temp_f"]["253"]["1"], 101.0)


if __name__ == "__main__":
    unittest.main()
