import unittest

from fastapi.testclient import TestClient

from src.api import app, parse_cors_origins
from src.features.modeling import BUCKETS
from src.models.serving_artifacts import EVENT_COLUMNS
from src.models.simulate import EVENT_TYPES, RAINY_MM

EVENT_KEYS = set(EVENT_COLUMNS)
BUCKET_KEYS = {
    "mins_since_end", "time_bin", "baseline", "actual", "predicted", "surge_actual", "surge_predicted",
    "fare_baseline", "fare_actual", "fare_predicted", "pay_baseline", "pay_actual", "pay_predicted",
}
SIMULATE_BUCKET_KEYS = {
    "mins_since_end", "time_bin", "baseline", "predicted", "surge_predicted",
    "fare_baseline", "fare_predicted", "pay_baseline", "pay_predicted",
}
SCENARIO = {"venue_zone_id": 181, "event_type": "basketball", "estimated_event_end": "2025-03-01T22:05:00"}

client = TestClient(app)


def events(**params):
    response = client.get("/events", params=params)
    response.raise_for_status()
    return response.json()


class EventsTests(unittest.TestCase):
    def test_lists_the_99_test_events_with_contract_fields(self):
        listed = events()
        self.assertEqual(len(listed), 99)
        self.assertTrue(all(set(event) == EVENT_KEYS for event in listed))
        self.assertRegex(listed[0]["event_start"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")
        self.assertTrue(any(event["attendance"] is None for event in listed))

    def test_each_filter_narrows_the_list(self):
        self.assertTrue(all(e["venue_zone_id"] == 93 for e in events(venue_zone_id=93)))
        self.assertTrue(all(e["event_type"] == "concert" for e in events(event_type="concert")))
        dated = events(date_from="2025-09-01", date_to="2025-09-30")
        self.assertTrue(dated)
        self.assertTrue(all(e["event_start"].startswith("2025-09") for e in dated))

    def test_filters_combine_and_an_empty_match_is_an_empty_list(self):
        combined = events(venue_zone_id=181, event_type="basketball", date_from="2025-10-01")
        self.assertTrue(combined)
        self.assertTrue(all(e["venue_zone_id"] == 181 and e["event_type"] == "basketball"
                            and e["event_start"] >= "2025-10-01" for e in combined))
        self.assertEqual(events(venue_zone_id=93, event_type="basketball"), [])


class DemandsTests(unittest.TestCase):
    def test_returns_eight_ordered_buckets_with_contract_fields(self):
        event_id = events()[0]["event_id"]
        buckets = client.get(f"/demands/{event_id}").json()
        self.assertEqual(tuple(b["mins_since_end"] for b in buckets), BUCKETS)
        self.assertTrue(all(set(b) == BUCKET_KEYS for b in buckets))
        first = buckets[0]
        self.assertAlmostEqual(first["predicted"], first["baseline"] + first["surge_predicted"])
        self.assertAlmostEqual(first["actual"], first["baseline"] + first["surge_actual"])

    def test_unknown_event_is_404(self):
        self.assertEqual(client.get("/demands/NOT_AN_EVENT").status_code, 404)


def post_scenario(**changes):
    return client.post("/simulate", json={**SCENARIO, **changes})


class SimulateTests(unittest.TestCase):
    def test_valid_scenario_returns_the_contract_shape(self):
        response = post_scenario(attendance=17_000, rain=True)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(set(body), {"buckets", "is_weekend", "precipitation_mm", "defaults_used", "warnings"})
        self.assertEqual(tuple(b["mins_since_end"] for b in body["buckets"]), BUCKETS)
        self.assertTrue(all(set(b) == SIMULATE_BUCKET_KEYS for b in body["buckets"]))
        self.assertEqual((body["is_weekend"], body["precipitation_mm"], body["defaults_used"]),
                         (1, RAINY_MM, []))

    def test_invalid_inputs_are_422(self):
        for case in ({"venue_zone_id": 181, "event_type": "baseball"}, {"attendance": 0},
                     {"attendance": 19_001}, {"temp_f": 70}, {"rain": "light"}, {"rain": 1},
                     {"attendance": True}, {"attendance": "17000"},
                     {"estimated_event_end": "2025-03-01T22:05:00+00:00"}):
            with self.subTest(case=case):
                self.assertEqual(post_scenario(**case).status_code, 422)

    def test_omitted_rain_is_dry_and_listed_as_default(self):
        body = post_scenario().json()
        self.assertEqual((body["precipitation_mm"], body["defaults_used"]), (0.0, ["attendance", "rain"]))

    def test_missing_required_field_is_422(self):
        body = {k: v for k, v in SCENARIO.items() if k != "event_type"}
        self.assertEqual(client.post("/simulate", json=body).status_code, 422)

    def test_options_equal_the_simulate_constants(self):
        options = client.get("/simulate/options").json()
        self.assertEqual(options, {"event_types": {str(venue): list(types) for venue, types in EVENT_TYPES.items()}})


class MetricsTests(unittest.TestCase):
    def test_metrics_returns_contract_shape_and_finite_values(self):
        response = client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(
            set(body),
            {"split_info", "models", "selection_reason", "shap_importance", "by_offset", "by_slice", "scatter_points"},
        )
        self.assertEqual(set(body["models"]), {"baseline", "ridge", "xgboost", "lightgbm"})
        self.assertTrue(body["shap_importance"])
        self.assertEqual(len(body["by_offset"]), 8)
        self.assertEqual(len(body["scatter_points"]), 792)


class CorsTests(unittest.TestCase):
    def test_allows_external_tunnel_and_production_origins(self):
        for origin in (
            "https://surge-demo.trycloudflare.com",
            "https://surgeegress.com",
            "https://www.surgeegress.com",
        ):
            with self.subTest(origin=origin):
                preflight = client.options(
                    "/simulate",
                    headers={
                        "Origin": origin,
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "content-type",
                    },
                )
                self.assertEqual(preflight.status_code, 200)
                self.assertEqual(preflight.headers.get("access-control-allow-origin"), "*")

                get_resp = client.get("/simulate/options", headers={"Origin": origin})
                self.assertEqual(get_resp.status_code, 200)
                self.assertEqual(get_resp.headers.get("access-control-allow-origin"), "*")

    def test_parse_cors_origins_supports_explicit_production_allowlist(self):
        self.assertEqual(parse_cors_origins("*"), ["*"])
        self.assertEqual(parse_cors_origins(""), ["*"])
        self.assertEqual(
            parse_cors_origins(" https://surgeegress.com , https://www.surgeegress.com "),
            ["https://surgeegress.com", "https://www.surgeegress.com"],
        )


if __name__ == "__main__":
    unittest.main()
