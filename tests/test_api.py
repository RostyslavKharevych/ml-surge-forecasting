import unittest

from fastapi.testclient import TestClient

from src.api import app
from src.features.modeling import BUCKETS
from src.models.serving_artifacts import EVENT_COLUMNS

EVENT_KEYS = set(EVENT_COLUMNS)
BUCKET_KEYS = {"mins_since_end", "time_bin", "baseline", "actual", "predicted", "surge_actual", "surge_predicted"}

client = TestClient(app)


def events(**params):
    response = client.get("/events", params=params)
    response.raise_for_status()
    return response.json()


class EventsTests(unittest.TestCase):
    def test_lists_the_98_test_events_with_contract_fields(self):
        listed = events()
        self.assertEqual(len(listed), 98)
        self.assertTrue(all(set(event) == EVENT_KEYS for event in listed))
        self.assertRegex(listed[0]["event_start"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")
        self.assertTrue(any(event["attendance"] is None for event in listed))

    def test_each_filter_narrows_the_list(self):
        self.assertTrue(all(e["venue_zone_id"] == 253 for e in events(venue_zone_id=253)))
        self.assertTrue(all(e["event_type"] == "concert" for e in events(event_type="concert")))
        dated = events(date_from="2025-09-01", date_to="2025-09-30")
        self.assertTrue(dated)
        self.assertTrue(all(e["event_start"].startswith("2025-09") for e in dated))

    def test_filters_combine_and_an_empty_match_is_an_empty_list(self):
        combined = events(venue_zone_id=189, event_type="basketball", date_from="2025-10-01")
        self.assertTrue(combined)
        self.assertTrue(all(e["venue_zone_id"] == 189 and e["event_type"] == "basketball"
                            and e["event_start"] >= "2025-10-01" for e in combined))
        self.assertEqual(events(venue_zone_id=253, event_type="basketball"), [])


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


if __name__ == "__main__":
    unittest.main()
