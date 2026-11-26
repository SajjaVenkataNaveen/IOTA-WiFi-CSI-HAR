"""Dependency-free localhost dashboard server with non-blocking SSE publication."""

from __future__ import annotations

from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
import time
from typing import Mapping
from urllib.parse import urlsplit


ACTIVITIES = ("EMPTY", "SITTING", "WALKING")
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
}


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class PredictionHub:
    """Thread-safe latest-value state; slow clients never create an event backlog."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._revision = 0
        self._prediction_id = 0
        self._latest_prediction: dict | None = None
        self._lifecycle = {
            "status": "starting",
            "message": "Recognition system is starting.",
            "timestamp": _utc_timestamp(),
        }

    def publish_lifecycle(self, status: str, message: str) -> dict:
        if not isinstance(status, str) or not status.strip():
            raise ValueError("Lifecycle status must be a non-empty string")
        if not isinstance(message, str):
            raise ValueError("Lifecycle message must be a string")
        event = {"status": status.strip(), "message": message, "timestamp": _utc_timestamp()}
        with self._condition:
            self._lifecycle = event
            self._revision += 1
            self._condition.notify_all()
            return dict(event)

    def publish_prediction(
        self,
        activity: str,
        confidence: float | None = None,
        probabilities: Mapping[str, float] | None = None,
    ) -> dict:
        if activity not in ACTIVITIES:
            raise ValueError(f"Unsupported activity: {activity!r}")
        if confidence is not None and (not isinstance(confidence, (int, float))
                                       or not math.isfinite(confidence)
                                       or not 0.0 <= float(confidence) <= 1.0):
            raise ValueError("Confidence must be a finite probability")
        clean_probabilities = None
        if probabilities is not None:
            if set(probabilities) != set(ACTIVITIES):
                raise ValueError("Probabilities must contain exactly EMPTY, SITTING and WALKING")
            clean_probabilities = {name: float(probabilities[name]) for name in ACTIVITIES}
            if (not all(math.isfinite(value) and 0.0 <= value <= 1.0
                        for value in clean_probabilities.values())
                    or not math.isclose(sum(clean_probabilities.values()), 1.0, abs_tol=1e-5)):
                raise ValueError("Probabilities must be finite and sum to one")
        with self._condition:
            self._prediction_id += 1
            event = {
                "prediction_id": self._prediction_id,
                "activity": activity,
                "timestamp": _utc_timestamp(),
                "published_monotonic_ns": time.monotonic_ns(),
                "stale_after_ms": 2500,
            }
            if confidence is not None:
                event["confidence"] = float(confidence)
            if clean_probabilities is not None:
                event["probabilities"] = clean_probabilities
            self._latest_prediction = event
            self._revision += 1
            self._condition.notify_all()
            return dict(event)

    def snapshot(self) -> tuple[int, dict, dict | None]:
        with self._condition:
            return self._revision, dict(self._lifecycle), (
                None if self._latest_prediction is None else dict(self._latest_prediction)
            )

    def wait_for_change(self, revision: int, timeout: float) -> tuple[int, dict, dict | None]:
        with self._condition:
            self._condition.wait_for(lambda: self._revision > revision, timeout=timeout)
            return self._revision, dict(self._lifecycle), (
                None if self._latest_prediction is None else dict(self._latest_prediction)
            )


class _DashboardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler, hub: PredictionHub, static_dir: Path):
        self.hub = hub
        self.static_dir = static_dir.resolve()
        super().__init__(address, handler)


class _DashboardHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "IotaDashboard/1.0"

    def log_message(self, format: str, *args) -> None:
        return

    def handle(self) -> None:
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            # Browsers routinely close keep-alive/SSE sockets during refresh or exit.
            return

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/events":
            self._serve_events()
            return
        item = STATIC_FILES.get(path)
        if item is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        filename, content_type = item
        target = (self.server.static_dir / filename).resolve()
        if target.parent != self.server.static_dir or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'")
        self.end_headers()
        self.wfile.write(data)

    def _write_event(self, event_name: str, payload: dict, event_id: int | None = None) -> None:
        chunks = []
        if event_id is not None:
            chunks.append(f"id: {event_id}\n")
        chunks.append(f"event: {event_name}\n")
        chunks.append("data: " + json.dumps(payload, separators=(",", ":")) + "\n\n")
        self.wfile.write("".join(chunks).encode("utf-8"))
        self.wfile.flush()

    def _serve_events(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate, no-transform")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        try:
            revision, lifecycle, prediction = self.server.hub.snapshot()
            self._write_event("lifecycle", lifecycle)
            last_lifecycle = lifecycle
            last_prediction_id = 0
            if prediction is not None:
                last_prediction_id = prediction["prediction_id"]
                self._write_event("prediction", prediction, last_prediction_id)
            while True:
                next_revision, lifecycle, prediction = self.server.hub.wait_for_change(revision, 10.0)
                if next_revision == revision:
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
                    continue
                revision = next_revision
                if lifecycle != last_lifecycle:
                    last_lifecycle = lifecycle
                    self._write_event("lifecycle", lifecycle)
                if prediction is not None and prediction["prediction_id"] > last_prediction_id:
                    last_prediction_id = prediction["prediction_id"]
                    self._write_event("prediction", prediction, last_prediction_id)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return


class DashboardServer:
    """Lifecycle wrapper. Server failure never owns or alters recognition state."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8000,
                 static_dir: Path | None = None) -> None:
        if not 0 <= int(port) <= 65535:
            raise ValueError("Dashboard port must be between 0 and 65535")
        self.hub = PredictionHub()
        directory = static_dir or Path(__file__).with_name("static")
        self._server = _DashboardHTTPServer((host, int(port)), _DashboardHandler,
                                            self.hub, Path(directory))
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        name="iota-dashboard", daemon=True)
        actual_host, actual_port = self._server.server_address[:2]
        self.url = f"http://{actual_host}:{actual_port}"

    def start(self) -> "DashboardServer":
        self._thread.start()
        return self

    def publish_lifecycle(self, status: str, message: str) -> dict:
        return self.hub.publish_lifecycle(status, message)

    def publish_prediction(self, activity: str, confidence: float | None = None,
                           probabilities: Mapping[str, float] | None = None) -> dict:
        return self.hub.publish_prediction(activity, confidence, probabilities)

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def start_dashboard(host: str = "127.0.0.1", port: int = 8000) -> DashboardServer:
    return DashboardServer(host=host, port=port).start()
