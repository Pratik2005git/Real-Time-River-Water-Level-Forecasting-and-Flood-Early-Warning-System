"""Unit & integration tests for Step 1: SQLite WAL database + TTL cache layer."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.db.cache import TTLCache
from src.db.database import DatabaseStore


SAMPLE_SHADOW_CSV = """logged_at_utc,issue_time_utc,status,mode,current_stage_ft,current_rioc1_category,qpf_24h_mm,ood_warning,h1_stage_ft,h1_lo_ft,h1_hi_ft,h3_stage_ft,h3_lo_ft,h3_hi_ft,h6_stage_ft,h6_lo_ft,h6_hi_ft,h12_stage_ft,h12_lo_ft,h12_hi_ft,h24_stage_ft,h24_lo_ft,h24_hi_ft
2026-12-01T04:27:31Z,2026-12-01 03:00:00,OK,full_hybrid,4.74,NONE,0.87,False,4.76,4.74,4.78,4.78,4.73,4.84,4.85,4.71,4.92,4.98,4.74,5.46,4.91,4.8,5.03
2026-12-01T09:01:05Z,2026-12-01 08:00:00,OK,full_hybrid,4.83,NONE,0.28,False,4.85,4.83,4.86,4.89,4.82,4.94,4.94,4.83,5.02,5.05,4.77,5.49,4.84,4.73,4.95
2026-12-01T17:40:40Z,2026-12-01 17:00:00,OK,full_hybrid,4.97,NONE,0.0,False,4.97,4.95,4.98,4.96,4.93,4.99,4.96,4.88,5.02,4.94,4.83,5.09,4.9,4.79,5.01
"""


class TestTTLCache(unittest.TestCase):
    def test_hit_miss_expiry_and_prefix_invalidation(self):
        c = TTLCache(default_ttl_s=10.0, max_entries=4)
        self.assertEqual(c.get("k1", now=100.0), (False, None))
        c.set("k1", {"stage": 4.97}, ttl_s=10.0, now=100.0)
        self.assertEqual(c.get("k1", now=105.0), (True, {"stage": 4.97}))
        # Expired at t=111.0
        self.assertEqual(c.get("k1", now=111.0), (False, None))
        # Prefix invalidation
        c.set("shadow:latest:24", [1], ttl_s=60.0, now=120.0)
        c.set("shadow:latest:48", [2], ttl_s=60.0, now=120.0)
        c.set("audit:status", {"ok": True}, ttl_s=60.0, now=120.0)
        removed = c.invalidate_prefix("shadow:")
        self.assertEqual(removed, 2)
        self.assertEqual(c.get("audit:status", now=121.0), (True, {"ok": True}))
        st = c.stats()
        self.assertGreaterEqual(st["hits"], 2)
        self.assertGreaterEqual(st["misses"], 2)
        self.assertGreater(st["hit_rate"], 0.0)


class TestDatabaseStore(unittest.TestCase):
    def test_schema_wal_csv_sync_and_simulations(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = DatabaseStore(root / "hydroaudit.db")
            st = db.stats()
            self.assertEqual(st["engine"], "sqlite3")
            self.assertEqual(st["journal_mode"].lower(), "wal")
            self.assertEqual(st["schema_version"], 1)

            # 1. Shadow CSV incremental sync
            csv_path = root / "shadow_forecasts.csv"
            csv_path.write_text(SAMPLE_SHADOW_CSV, encoding="utf-8")
            inserted = db.sync_shadow_csv(csv_path)
            self.assertEqual(inserted, 3)
            # Re-syncing unchanged file inserts 0
            self.assertEqual(db.sync_shadow_csv(csv_path), 0)

            res = db.get_shadow_latest(limit=2, csv_path=csv_path)
            self.assertTrue(res["available"])
            self.assertEqual(res["count"], 3)
            self.assertEqual(len(res["history"]), 2)
            self.assertAlmostEqual(res["latest"]["current_stage_ft"], 4.97)
            self.assertFalse(res["latest"]["ood_warning"])

            # 2. Simulation catalog upsert, dir sync, and delete
            sim_dir = root / "simulations"
            sim_dir.mkdir()
            sim_file = sim_dir / "feb_storm.json"
            sim_file.write_text(json.dumps({
                "name": "Feb 2025 Storm",
                "timestamps": ["2025-02-04T00:00:00Z", "2025-02-04T01:00:00Z"],
                "obs_gue_h": [34.2, 38.74],
                "true_peak_stage_ft": 38.74,
            }), encoding="utf-8")
            synced = db.sync_simulations_dir(sim_dir)
            self.assertEqual(synced, 1)
            sims = db.list_simulations(sim_dir)
            self.assertEqual(len(sims), 1)
            self.assertEqual(sims[0]["id"], "feb_storm")
            self.assertAlmostEqual(sims[0]["peak_ft"], 38.74)

            self.assertTrue(db.delete_simulation("feb_storm"))
            self.assertEqual(len(db.list_simulations()), 0)

            # 3. API request audit logging
            db.log_api_event({
                "request_id": "req-001",
                "endpoint": "/forecast/issue",
                "status": "OK",
                "mode": "full_hybrid",
                "model_version": "809161e5e77b9ce7",
                "current_stage_ft": 4.97,
                "ood_extrapolation_warning": False,
                "latency_ms": 142.3,
                "n_records": 384,
            })
            self.assertEqual(db.stats()["tables"]["api_request_events"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
