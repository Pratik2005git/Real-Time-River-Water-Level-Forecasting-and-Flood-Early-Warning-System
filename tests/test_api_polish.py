"""Unit & integration tests for Step 2: Request-ID tracing, security headers, JSON access logs, and OpenAPI tags."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import ACCESS_LOG, app


class TestApiPolish(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_request_id_and_security_headers(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertIn("x-request-id", r.headers)
        self.assertGreaterEqual(len(r.headers["x-request-id"]), 8)
        self.assertIn("x-process-time-ms", r.headers)
        self.assertEqual(r.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(r.headers.get("x-frame-options"), "SAMEORIGIN")

    def test_incoming_request_id_propagated(self):
        r = self.client.get("/health", headers={"X-Request-ID": "trace-demo-42"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers.get("x-request-id"), "trace-demo-42")

    def test_structured_error_envelope_includes_request_id(self):
        r = self.client.get("/simulations/nonexistent_scenario_xyz", headers={"X-Request-ID": "err-trace-99"})
        self.assertEqual(r.status_code, 404)
        body = r.json()
        self.assertIn("detail", body)
        self.assertEqual(body.get("status_code"), 404)
        self.assertEqual(body.get("request_id"), "err-trace-99")

    def test_openapi_grouped_tags(self):
        r = self.client.get("/openapi.json")
        self.assertEqual(r.status_code, 200)
        spec = r.json()
        tag_names = {t["name"] for t in spec.get("tags", [])}
        for expected in ("Forecasting", "Live Shadow & Telemetry", "Wave Simulator", "Monitoring & Audit", "System & Database"):
            self.assertIn(expected, tag_names)

    def test_access_log_written_as_json(self):
        r = self.client.get("/db/stats", headers={"X-Request-ID": "log-check-77"})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(Path(ACCESS_LOG).exists())
        lines = Path(ACCESS_LOG).read_text(encoding="utf-8").strip().splitlines()
        last = json.loads(lines[-1])
        self.assertEqual(last["request_id"], "log-check-77")
        self.assertEqual(last["path"], "/db/stats")
        self.assertEqual(last["status_code"], 200)
        self.assertIn("latency_ms", last)


if __name__ == "__main__":
    unittest.main(verbosity=2)
