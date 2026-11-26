"""Measure dashboard publication and localhost SSE delivery; no model or serial I/O."""

import http.client
import json
import statistics
import time

from dashboard.server import DashboardServer, PredictionHub
from dashboard.test_dashboard import read_sse_event


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * fraction))]


def main():
    hub = PredictionHub()
    samples = []
    for _ in range(20_000):
        start = time.perf_counter_ns()
        hub.publish_prediction("EMPTY")
        samples.append((time.perf_counter_ns() - start) / 1_000)
    print(f"No-client publish: median={statistics.median(samples):.2f}us "
          f"p95={percentile(samples, .95):.2f}us max={max(samples):.2f}us")

    server = DashboardServer(port=0).start()
    host, port = server._server.server_address[:2]
    connection = http.client.HTTPConnection(host, port, timeout=3)
    connection.request("GET", "/events")
    response = connection.getresponse()
    read_sse_event(response)
    latencies = []
    try:
        for index in range(200):
            activity = ("EMPTY", "SITTING", "WALKING")[index % 3]
            start = time.perf_counter_ns()
            expected = server.publish_prediction(activity)
            received = read_sse_event(response)["data"]
            if received["prediction_id"] != expected["prediction_id"]:
                raise RuntimeError("SSE ordering mismatch")
            latencies.append((time.perf_counter_ns() - start) / 1_000_000)
    finally:
        connection.close()
        server.stop()
    print(f"One-client localhost SSE: median={statistics.median(latencies):.3f}ms "
          f"p95={percentile(latencies, .95):.3f}ms max={max(latencies):.3f}ms")
    print("Browser DOM/render latency is not measured by this Python harness.")


if __name__ == "__main__":
    main()
