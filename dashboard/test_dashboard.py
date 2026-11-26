"""Software-only dashboard tests. No serial port or model is started."""

import http.client
import json
from pathlib import Path
import threading
import time
import unittest
from urllib.request import urlopen

from dashboard.server import ACTIVITIES, DashboardServer, PredictionHub


def read_sse_event(response):
    event = {"event": "message"}
    while True:
        raw = response.readline()
        if not raw:
            raise EOFError("SSE stream closed")
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if "data" in event:
                event["data"] = json.loads(event["data"])
                return event
            event = {"event": "message"}
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value.lstrip()
        if field in ("event", "data", "id"):
            event[field] = value


class HubTests(unittest.TestCase):
    def test_initial_state_has_no_fake_prediction(self):
        revision, lifecycle, prediction = PredictionHub().snapshot()
        self.assertEqual(revision, 0)
        self.assertEqual(lifecycle["status"], "starting")
        self.assertIsNone(prediction)

    def test_required_sequence_and_repeated_values_remain_ordered(self):
        hub = PredictionHub()
        sequence = ["EMPTY", "SITTING", "WALKING", "WALKING", "EMPTY"]
        events = [hub.publish_prediction(activity, .9,
                  {name: (.9 if name == activity else .05) for name in ACTIVITIES})
                  for activity in sequence]
        self.assertEqual([event["activity"] for event in events], sequence)
        self.assertEqual([event["prediction_id"] for event in events], [1, 2, 3, 4, 5])
        self.assertEqual(hub.snapshot()[2]["activity"], "EMPTY")

    def test_invalid_events_are_rejected(self):
        hub = PredictionHub()
        with self.assertRaises(ValueError):
            hub.publish_prediction("STANDING")
        with self.assertRaises(ValueError):
            hub.publish_prediction("EMPTY", 2.0)
        with self.assertRaises(ValueError):
            hub.publish_prediction("EMPTY", .5, {"EMPTY": 1.0})

    def test_publication_state_is_bounded_under_slow_client_load(self):
        hub = PredictionHub()
        started = time.perf_counter()
        for index in range(20_000):
            hub.publish_prediction(ACTIVITIES[index % 3])
        elapsed = time.perf_counter() - started
        _, _, latest = hub.snapshot()
        self.assertEqual(latest["prediction_id"], 20_000)
        self.assertLess(elapsed, 2.0)


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.server = DashboardServer(port=0).start()
        self.host, self.port = self.server._server.server_address[:2]

    def tearDown(self):
        self.server.stop()

    def connect_events(self):
        connection = http.client.HTTPConnection(self.host, self.port, timeout=3)
        connection.request("GET", "/events", headers={"Accept": "text/event-stream"})
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader("Content-Type"), "text/event-stream; charset=utf-8")
        return connection, response

    def test_static_frontend_loads_and_uses_walking_not_standing(self):
        with urlopen(self.server.url + "/", timeout=3) as response:
            html = response.read().decode("utf-8")
        self.assertIn("WAITING", html)
        self.assertIn("WALKING", html)
        self.assertNotIn("STANDING", html)
        with urlopen(self.server.url + "/app.js", timeout=3) as response:
            self.assertIn("EventSource", response.read().decode("utf-8"))

    def test_sse_push_latest_replay_multiple_clients_and_refresh(self):
        connections = []
        try:
            first_conn, first = self.connect_events(); connections.append(first_conn)
            second_conn, second = self.connect_events(); connections.append(second_conn)
            self.assertEqual(read_sse_event(first)["event"], "lifecycle")
            self.assertEqual(read_sse_event(second)["event"], "lifecycle")

            published = self.server.publish_prediction(
                "SITTING", .96, {"EMPTY": .01, "SITTING": .96, "WALKING": .03})
            first_event = read_sse_event(first)
            second_event = read_sse_event(second)
            self.assertEqual(first_event["data"], published)
            self.assertEqual(second_event["data"], published)

            refresh_conn, refreshed = self.connect_events(); connections.append(refresh_conn)
            self.assertEqual(read_sse_event(refreshed)["event"], "lifecycle")
            replay = read_sse_event(refreshed)
            self.assertEqual(replay["data"]["prediction_id"], published["prediction_id"])
            self.assertEqual(replay["data"]["activity"], "SITTING")
        finally:
            for connection in connections:
                connection.close()

    def test_shutdown_is_clean(self):
        self.server.stop()
        self.server.stop = lambda: None
        self.assertFalse(self.server._thread.is_alive())


if __name__ == "__main__":
    unittest.main()
