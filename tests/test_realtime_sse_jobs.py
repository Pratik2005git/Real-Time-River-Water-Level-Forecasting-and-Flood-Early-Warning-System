"""Unit & integration tests for Step 3: SSE broker, threshold alerts, and non-blocking background jobs."""
from __future__ import annotations

import asyncio
import sys
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import app
from src.api.realtime import SSEBroker, ShadowJobRunner, evaluate_flood_threshold
from src.db.cache import TTLCache
from src.db.database import DatabaseStore


class TestThresholdEvaluator(unittest.TestCase):
    def test_below_action_returns_none(self):
        self.assertIsNone(evaluate_flood_threshold({"current_stage_ft": 4.97, "h12_hi_ft": 5.09}))

    def test_action_and_minor_flood_levels(self):
        a = evaluate_flood_threshold({"current_stage_ft": 28.0, "h12_hi_ft": 31.8})
        self.assertIsNotNone(a)
        self.assertEqual(a["severity"], "ACTION")
        self.assertAlmostEqual(a["stage_ft"], 31.8)

        m = evaluate_flood_threshold({"current_stage_ft": 30.5, "h12_hi_ft": 35.2})
        self.assertIsNotNone(m)
        self.assertEqual(m["severity"], "MINOR_FLOOD")
        self.assertAlmostEqual(m["stage_ft"], 35.2)


class TestSSEBrokerAndJobRunner(unittest.TestCase):
    def test_sse_broker_publish_and_receive(self):
        async def _run():
            broker = SSEBroker()
            gen = broker.subscribe(keepalive_s=1.0)
            first = await gen.__anext__()
            self.assertIn("event: connected", first)
            delivered = broker.publish("forecast_update", {"count": 9, "stage_ft": 4.97})
            self.assertEqual(delivered, 1)
            second = await gen.__anext__()
            self.assertIn("event: forecast_update", second)
            self.assertIn("4.97", second)
            await gen.aclose()

        asyncio.run(_run())

    def test_non_blocking_job_completes_and_persists_in_sqlite(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = DatabaseStore(root / "test.db")
            cache = TTLCache()
            csv_path = root / "shadow_forecasts.csv"
            csv_path.write_text(
                "logged_at_utc,issue_time_utc,status,mode,current_stage_ft,current_rioc1_category,qpf_24h_mm,ood_warning,h1_stage_ft,h1_lo_ft,h1_hi_ft,h3_stage_ft,h3_lo_ft,h3_hi_ft,h6_stage_ft,h6_lo_ft,h6_hi_ft,h12_stage_ft,h12_lo_ft,h12_hi_ft,h24_stage_ft,h24_lo_ft,h24_hi_ft\n"
                "2026-12-02T16:00:00Z,2026-12-02 15:00:00,OK,full_hybrid,4.97,NONE,0.0,False,4.97,4.95,4.98,4.96,4.93,4.99,4.96,4.88,5.02,4.94,4.83,5.09,4.9,4.79,5.01\n",
                encoding="utf-8",
            )
            runner = ShadowJobRunner()
            job, already = runner.start_shadow_refresh(
                db=db,
                cache=cache,
                base_dir=root,
                runner_path=root / "dummy.py",
                shadow_csv=csv_path,
                cmd_override=[sys.executable, "-c", "print('ok')"],
            )
            self.assertFalse(already)
            self.assertIn(job["status"], ("queued", "running"))

            # Wait up to 5s for background thread to finish
            for _ in range(50):
                cur = db.get_job(job["job_id"])
                if cur and cur["status"] == "completed":
                    break
                time.sleep(0.1)
            cur = db.get_job(job["job_id"])
            self.assertIsNotNone(cur)
            self.assertEqual(cur["status"], "completed")
            self.assertEqual(cur["progress_pct"], 100)
            self.assertEqual(db.stats()["tables"]["shadow_forecasts"], 1)

    def test_api_jobs_and_test_alert_endpoints(self):
        client = TestClient(app)
        rj = client.get("/jobs")
        self.assertEqual(rj.status_code, 200)
        self.assertIn("jobs", rj.json())

        ra = client.post("/alerts/test", json={"stage_ft": 34.8, "driver": "+12h 90% Upper (Demo)"})
        self.assertEqual(ra.status_code, 200)
        body = ra.json()
        self.assertTrue(body["sent"])
        self.assertEqual(body["alert"]["severity"], "MINOR_FLOOD")


if __name__ == "__main__":
    unittest.main(verbosity=2)
