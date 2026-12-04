"""Unit & integration tests for Step 4/5: Offline-First PWA manifest, Service Worker, icons, and modular pwa.js hooks."""
from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from src.api.app import app


class TestPwaEndpoints(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_manifest_json_valid(self):
        r = self.client.get("/manifest.json")
        self.assertEqual(r.status_code, 200)
        self.assertIn("application/manifest+json", r.headers.get("content-type", ""))
        m = r.json()
        self.assertEqual(m.get("display"), "standalone")
        self.assertEqual(m.get("start_url"), "/")
        sizes = {i["sizes"] for i in m.get("icons", [])}
        self.assertIn("192x192", sizes)
        self.assertIn("512x512", sizes)

    def test_service_worker_headers_and_body(self):
        r = self.client.get("/sw.js")
        self.assertEqual(r.status_code, 200)
        self.assertIn("javascript", r.headers.get("content-type", ""))
        self.assertEqual(r.headers.get("service-worker-allowed"), "/")
        self.assertIn("no-cache", r.headers.get("cache-control", ""))
        self.assertIn("hydroaudit-api-v1", r.text)
        self.assertIn("/stream/", r.text)

    def test_pwa_icons_and_traversal_guard(self):
        for name in ("icon-192.png", "icon-512.png"):
            r = self.client.get(f"/icons/{name}")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.headers.get("content-type"), "image/png")
            self.assertTrue(r.content.startswith(b"\x89PNG"))
        bad = self.client.get("/icons/evil.png")
        self.assertEqual(bad.status_code, 404)

    def test_dashboard_includes_pwa_hooks(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn('rel="manifest" href="/manifest.json"', r.text)
        self.assertIn('id="pwaInstallBtn"', r.text)
        self.assertIn('id="offlineStormBanner"', r.text)
        self.assertIn('/static/js/pwa.js', r.text)
        rpwa = self.client.get("/static/js/pwa.js")
        self.assertEqual(rpwa.status_code, 200)
        self.assertIn('serviceWorker.register("/sw.js"', rpwa.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
