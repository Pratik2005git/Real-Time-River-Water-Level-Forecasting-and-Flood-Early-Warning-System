"""Unit & integration tests for Step 5: Modular frontend static assets, MIME types, and traversal guards."""
from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from src.api.app import app


class TestModularFrontend(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_modular_static_assets_served(self):
        expected = [
            ("/static/css/hydroaudit.css", "text/css"),
            ("/static/js/platform-data.js", "javascript"),
            ("/static/js/api-client.js", "javascript"),
            ("/static/js/app.js", "javascript"),
            ("/static/js/realtime.js", "javascript"),
            ("/static/js/pwa.js", "javascript"),
        ]
        for path, mime_part in expected:
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200, f"Failed {path}")
            self.assertIn(mime_part, r.headers.get("content-type", ""))
            self.assertGreater(len(r.text), 100)

    def test_static_path_traversal_blocked(self):
        r = self.client.get("/static/%2e%2e/sw.js")
        self.assertEqual(r.status_code, 404)
        r2 = self.client.get("/static/js/does_not_exist.js")
        self.assertEqual(r2.status_code, 404)

    def test_html_shell_is_lean_and_references_modules(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertLess(len(r.text), 130_000)  # Down from ~385 KB monolith!
        for asset in (
            "/static/css/hydroaudit.css",
            "/static/js/platform-data.js",
            "/static/js/api-client.js",
            "/static/js/app.js",
            "/static/js/realtime.js",
            "/static/js/pwa.js",
        ):
            self.assertIn(asset, r.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
