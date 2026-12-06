import unittest

import numpy as np
import pandas as pd

from src.features.modeling import BUCKETS
from src.models.simulate import RAINY_MM, ScenarioError, load_artifacts, simulate


class Preprocessor:
    """Passes rain and temp through so tests can see what reached the model."""
    def get_feature_names_out(self):
        return np.array(["precipitation_mm", "temp_f"])

    def transform(self, rows):
        return rows[["precipitation_mm", "temp_f"]].to_numpy()


class Model:
    n_features_in_ = 2

    def predict(self, X):
        return X[:, 0] + 1.0


def tiny_artifacts():
    slots = pd.date_range("2025-01-01", periods=96, freq="15min").strftime("%H:%M")
    baseline = pd.DataFrame([dict(venue_zone_id=zone, day_of_week=day, slot=slot, y_baseline=float(10 * day))
                             for zone in (181, 93) for day in range(7) for slot in slots])
    months = {str(month): 50.0 + month for month in range(1, 13)}
    citi = {month: temp + 10.0 for month, temp in months.items()}
    return {"bundle": {"preprocessor": Preprocessor(), "model": Model(),
                       "feature_names": ["precipitation_mm", "temp_f"]},
            "baseline": baseline, "defaults": {"temp_f": {"181": months, "93": citi}}}


SATURDAY_CONCERT = dict(venue_zone_id=181, event_type="concert", estimated_event_end="2025-03-01 22:05")


class SimulateTests(unittest.TestCase):
    def setUp(self):
        self.artifacts = tiny_artifacts()

    def run_scenario(self, **changes):
        return simulate(self.artifacts, **dict(SATURDAY_CONCERT, **changes))

    def test_buckets_add_typical_baseline_to_surge(self):
        result = self.run_scenario(rain=True, attendance=15_000, estimated_event_end="2025-03-01 23:05")
        buckets = pd.DataFrame(result["buckets"])
        self.assertEqual(buckets.mins_since_end.tolist(), list(BUCKETS))
        self.assertEqual(list(buckets.columns), ["mins_since_end", "time_bin", "baseline", "predicted",
                                                 "surge_predicted", "fare_baseline", "fare_predicted",
                                                 "pay_baseline", "pay_predicted"])
        self.assertEqual(buckets.time_bin.iloc[2], pd.Timestamp("2025-03-01 23:00"))
        # Saturday (day 5) before midnight, Sunday (day 6) after it.
        self.assertEqual(buckets.baseline.tolist(), [50.0] * 6 + [60.0] * 2)
        self.assertTrue((buckets.surge_predicted == RAINY_MM + 1.0).all())
        self.assertTrue((buckets.predicted == buckets.baseline + buckets.surge_predicted).all())
        self.assertEqual(result["precipitation_mm"], RAINY_MM)
        self.assertEqual(result["defaults_used"], [])
        self.assertEqual(result["warnings"], [])

    def test_defaults_fill_missing_inputs_and_are_listed(self):
        result = self.run_scenario()
        self.assertEqual(result["defaults_used"], ["attendance", "rain"])
        self.assertEqual(result["precipitation_mm"], 0.0)
        self.assertTrue(all(b["surge_predicted"] == 1.0 for b in result["buckets"]))

    def test_temp_default_is_venue_month_value(self):
        self.artifacts["bundle"]["model"].predict = lambda X: X[:, 1]
        result = self.run_scenario(rain=False)
        self.assertTrue(all(b["surge_predicted"] == 53.0 for b in result["buckets"]))  # March
        self.assertEqual((result["precipitation_mm"], result["defaults_used"]), (0.0, ["attendance"]))
        citi = self.run_scenario(venue_zone_id=93, event_type="baseball")
        self.assertTrue(all(b["surge_predicted"] == 63.0 for b in citi["buckets"]))

    def test_is_weekend_is_fri_to_sun_from_end(self):
        self.assertEqual(self.run_scenario()["is_weekend"], 1)
        self.assertEqual(self.run_scenario(estimated_event_end="2025-03-04 22:00")["is_weekend"], 0)

    def test_invalid_scenarios_raise_scenario_error(self):
        cases = [dict(event_type="baseball"), dict(venue_zone_id=93, event_type="basketball"),
                 dict(venue_zone_id=999), dict(attendance=0), dict(attendance=19_001), dict(attendance=1.5),
                 dict(attendance=True), dict(rain="light"), dict(rain=1), dict(estimated_event_end="not a date"),
                 dict(estimated_event_end="2025-03-01T22:00-05:00"), dict(estimated_event_end=None)]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ScenarioError):
                self.run_scenario(**case)

    def test_disallowed_pair_message_lists_allowed_types(self):
        with self.assertRaisesRegex(ScenarioError, "family_show"):
            self.run_scenario(event_type="baseball")

    def test_capacity_is_per_venue(self):
        result = self.run_scenario(venue_zone_id=93, event_type="baseball", attendance=42_000)
        self.assertEqual(len(result["buckets"]), len(BUCKETS))

    def test_warnings(self):
        self.assertEqual(self.run_scenario(venue_zone_id=93)["warnings"], ["low_data_event_type"])
        self.assertEqual(self.run_scenario(estimated_event_end="2026-01-03 22:00")["warnings"],
                         ["school_holidays_unknown"])

    def test_companion_fare_and_pay_predictions(self):
        art = tiny_artifacts()
        art["baseline"]["fare_baseline"] = 22.0
        art["baseline"]["pay_baseline"] = 17.0
        art["fare_bundle"] = {"preprocessor": Preprocessor(), "model": Model(),
                              "feature_names": ["precipitation_mm", "temp_f"]}
        art["pay_bundle"] = {"preprocessor": Preprocessor(), "model": Model(),
                             "feature_names": ["precipitation_mm", "temp_f"]}
        result = simulate(art, **dict(SATURDAY_CONCERT, rain=True))
        for b in result["buckets"]:
            self.assertEqual(b["fare_baseline"], 22.0)
            self.assertEqual(b["fare_predicted"], 22.0 + RAINY_MM + 1.0)
            self.assertEqual(b["pay_baseline"], 17.0)
            self.assertEqual(b["pay_predicted"], 17.0 + RAINY_MM + 1.0)


class CommittedArtifactTests(unittest.TestCase):
    def test_barclays_saturday_concert_is_finite(self):
        result = simulate(load_artifacts(), **SATURDAY_CONCERT)
        buckets = pd.DataFrame(result["buckets"])
        self.assertEqual(buckets.mins_since_end.tolist(), list(BUCKETS))
        self.assertTrue(np.isfinite(buckets[["baseline", "predicted", "surge_predicted"]].to_numpy()).all())
        self.assertEqual(result["is_weekend"], 1)
        self.assertEqual(result["defaults_used"], ["attendance", "rain"])


if __name__ == "__main__":
    unittest.main()
