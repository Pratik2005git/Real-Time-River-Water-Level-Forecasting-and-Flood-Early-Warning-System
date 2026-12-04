"""SQLite relational storage layer (WAL mode, versioned migrations, indexed queries)."""
from __future__ import annotations

import csv
import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA_VERSION = 1

_MIGRATION_V1_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS shadow_forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    logged_at_utc TEXT NOT NULL UNIQUE,
    issue_time_utc TEXT NOT NULL,
    status TEXT NOT NULL,
    mode TEXT,
    current_stage_ft REAL,
    current_rioc1_category TEXT,
    qpf_24h_mm REAL,
    ood_warning INTEGER NOT NULL DEFAULT 0,
    h1_stage_ft REAL, h1_lo_ft REAL, h1_hi_ft REAL,
    h3_stage_ft REAL, h3_lo_ft REAL, h3_hi_ft REAL,
    h6_stage_ft REAL, h6_lo_ft REAL, h6_hi_ft REAL,
    h12_stage_ft REAL, h12_lo_ft REAL, h12_hi_ft REAL,
    h24_stage_ft REAL, h24_lo_ft REAL, h24_hi_ft REAL
);

CREATE INDEX IF NOT EXISTS idx_shadow_logged_at ON shadow_forecasts(logged_at_utc DESC);
CREATE INDEX IF NOT EXISTS idx_shadow_issue_time ON shadow_forecasts(issue_time_utc DESC);

CREATE TABLE IF NOT EXISTS simulation_scenarios (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    steps INTEGER NOT NULL CHECK(steps >= 0),
    peak_ft REAL,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    file_path TEXT NOT NULL,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sim_updated ON simulation_scenarios(updated_utc DESC);

CREATE TABLE IF NOT EXISTS api_request_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    logged_at_utc TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    status TEXT,
    reason TEXT,
    mode TEXT,
    model_version TEXT,
    issue_time_utc TEXT,
    current_stage_ft REAL,
    ood_warning INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL,
    n_records INTEGER
);

CREATE INDEX IF NOT EXISTS idx_req_logged_at ON api_request_events(logged_at_utc DESC);
CREATE INDEX IF NOT EXISTS idx_req_endpoint ON api_request_events(endpoint);

CREATE TABLE IF NOT EXISTS background_jobs (
    job_id TEXT PRIMARY KEY,
    job_type TEXT NOT NULL,
    status TEXT NOT NULL,
    progress_pct INTEGER NOT NULL DEFAULT 0 CHECK(progress_pct BETWEEN 0 AND 100),
    stage_label TEXT,
    message TEXT,
    started_utc TEXT NOT NULL,
    finished_utc TEXT,
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_jobs_started ON background_jobs(started_utc DESC);
"""

_SHADOW_FLOAT_COLS = (
    "current_stage_ft", "qpf_24h_mm",
    "h1_stage_ft", "h1_lo_ft", "h1_hi_ft",
    "h3_stage_ft", "h3_lo_ft", "h3_hi_ft",
    "h6_stage_ft", "h6_lo_ft", "h6_hi_ft",
    "h12_stage_ft", "h12_lo_ft", "h12_hi_ft",
    "h24_stage_ft", "h24_lo_ft", "h24_hi_ft",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if f != f else f  # NaN guard
    except (TypeError, ValueError):
        return None


def _to_bool_int(val: Any) -> int:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)):
        return 1 if val else 0
    return 1 if str(val).strip().lower() in ("1", "true", "yes") else 0


class DatabaseStore:
    """Thread-safe SQLite repository with WAL concurrency, migrations, and CSV/JSON sync."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._last_csv_mtime: float = -1.0
        self._last_sim_sync: float = -1.0
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self.connect() as conn:
            conn.executescript(_MIGRATION_V1_SQL)
            cur = conn.execute("SELECT version FROM schema_migrations WHERE version = ?", (SCHEMA_VERSION,))
            if cur.fetchone() is None:
                conn.execute(
                    "INSERT INTO schema_migrations (version, name, applied_at_utc) VALUES (?, ?, ?)",
                    (SCHEMA_VERSION, "initial_hydroaudit_schema", _utc_now()),
                )

    # ---- Shadow forecasts ----

    def sync_shadow_csv(self, csv_path: Path, force: bool = False) -> int:
        """Incrementally import new rows from logs/shadow_forecasts.csv into SQLite."""
        if not csv_path.exists():
            return 0
        mtime = csv_path.stat().st_mtime
        if not force and mtime == self._last_csv_mtime:
            return 0
        inserted = 0
        with self._lock:
            if not force and mtime == self._last_csv_mtime:
                return 0
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            if rows:
                sql = """
                INSERT OR IGNORE INTO shadow_forecasts (
                    logged_at_utc, issue_time_utc, status, mode,
                    current_stage_ft, current_rioc1_category, qpf_24h_mm, ood_warning,
                    h1_stage_ft, h1_lo_ft, h1_hi_ft,
                    h3_stage_ft, h3_lo_ft, h3_hi_ft,
                    h6_stage_ft, h6_lo_ft, h6_hi_ft,
                    h12_stage_ft, h12_lo_ft, h12_hi_ft,
                    h24_stage_ft, h24_lo_ft, h24_hi_ft
                ) VALUES (?,?,?,?, ?,?,?,?, ?,?,?, ?,?,?, ?,?,?, ?,?,?, ?,?,?)
                """
                with self.connect() as conn:
                    for r in rows:
                        logged = (r.get("logged_at_utc") or "").strip()
                        if not logged:
                            continue
                        params = (
                            logged,
                            (r.get("issue_time_utc") or "").strip(),
                            (r.get("status") or "OK").strip(),
                            (r.get("mode") or "").strip() or None,
                            _to_float(r.get("current_stage_ft")),
                            (r.get("current_rioc1_category") or "NONE").strip(),
                            _to_float(r.get("qpf_24h_mm")),
                            _to_bool_int(r.get("ood_warning")),
                            *(_to_float(r.get(c)) for c in _SHADOW_FLOAT_COLS[2:]),
                        )
                        cur = conn.execute(sql, params)
                        inserted += cur.rowcount
            self._last_csv_mtime = mtime
        return inserted

    def get_shadow_latest(self, limit: int = 24, csv_path: Path | None = None) -> dict[str, Any]:
        """Return the latest N shadow forecast cycles in chronological order (API-compatible)."""
        if csv_path is not None:
            self.sync_shadow_csv(csv_path)
        with self.connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM shadow_forecasts").fetchone()[0])
            if total == 0:
                return {"available": False, "count": 0, "latest": None, "history": [], "source": "sqlite"}
            rows = conn.execute(
                "SELECT * FROM shadow_forecasts ORDER BY logged_at_utc DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        records = []
        for row in reversed(rows):
            d = dict(row)
            d.pop("id", None)
            d["ood_warning"] = bool(d["ood_warning"])
            records.append(d)
        return {
            "available": True,
            "count": total,
            "latest": records[-1],
            "history": records,
            "source": "sqlite",
        }

    # ---- Simulation scenario metadata catalog ----

    def sync_simulations_dir(self, sim_dir: Path, force: bool = False) -> int:
        """Index existing data/simulations/*.json files into SQLite so listing avoids reading 25 MB files."""
        if not sim_dir.exists():
            return 0
        dir_mtime = sim_dir.stat().st_mtime
        if not force and dir_mtime == self._last_sim_sync:
            return 0
        synced = 0
        with self._lock:
            disk_files = {p.stem: p for p in sim_dir.glob("*.json")}
            with self.connect() as conn:
                existing = {
                    r["id"]: r["updated_utc"]
                    for r in conn.execute("SELECT id, updated_utc FROM simulation_scenarios").fetchall()
                }
                # Remove DB rows whose files were deleted outside the API
                for stale_id in set(existing) - set(disk_files):
                    conn.execute("DELETE FROM simulation_scenarios WHERE id = ?", (stale_id,))
                for sim_id, path in disk_files.items():
                    st = path.stat()
                    upd = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    if existing.get(sim_id) == upd and not force:
                        continue
                    try:
                        payload = json.loads(path.read_text(encoding="utf-8"))
                        ts = payload.get("timestamps") or []
                        name = str(payload.get("name") or sim_id)
                        peak = _to_float(payload.get("true_peak_stage_ft"))
                        steps = len(ts)
                    except Exception:
                        continue
                    conn.execute(
                        """
                        INSERT INTO simulation_scenarios (id, name, steps, peak_ft, size_bytes, file_path, created_utc, updated_utc)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            name=excluded.name, steps=excluded.steps, peak_ft=excluded.peak_ft,
                            size_bytes=excluded.size_bytes, file_path=excluded.file_path, updated_utc=excluded.updated_utc
                        """,
                        (sim_id, name, steps, peak, st.st_size, f"data/simulations/{sim_id}.json", upd, upd),
                    )
                    synced += 1
            self._last_sim_sync = dir_mtime
        return synced

    def upsert_simulation(self, sim_id: str, name: str, steps: int, peak_ft: float | None, size_bytes: int, file_path: str) -> None:
        now = _utc_now()
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO simulation_scenarios (id, name, steps, peak_ft, size_bytes, file_path, created_utc, updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name, steps=excluded.steps, peak_ft=excluded.peak_ft,
                    size_bytes=excluded.size_bytes, file_path=excluded.file_path, updated_utc=excluded.updated_utc
                """,
                (sim_id, name, int(steps), _to_float(peak_ft), int(size_bytes), file_path, now, now),
            )

    def delete_simulation(self, sim_id: str) -> bool:
        with self._lock, self.connect() as conn:
            cur = conn.execute("DELETE FROM simulation_scenarios WHERE id = ?", (sim_id,))
            return cur.rowcount > 0

    def list_simulations(self, sim_dir: Path | None = None) -> list[dict[str, Any]]:
        if sim_dir is not None:
            self.sync_simulations_dir(sim_dir)
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, name, steps, peak_ft, size_bytes, updated_utc FROM simulation_scenarios ORDER BY updated_utc DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- API Request Audit Events ----

    def log_api_event(self, ev: dict[str, Any]) -> None:
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO api_request_events (
                    request_id, logged_at_utc, endpoint, status, reason, mode,
                    model_version, issue_time_utc, current_stage_ft, ood_warning, latency_ms, n_records
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(ev.get("request_id") or ""),
                    _utc_now(),
                    str(ev.get("endpoint") or ""),
                    ev.get("status"),
                    ev.get("reason"),
                    ev.get("mode"),
                    ev.get("model_version"),
                    ev.get("issue_time_utc"),
                    _to_float(ev.get("current_stage_ft")),
                    _to_bool_int(ev.get("ood_extrapolation_warning")),
                    _to_float(ev.get("latency_ms")),
                    ev.get("n_records"),
                ),
            )


    # ---- Background Jobs ----

    def create_job(self, job_id: str, job_type: str, stage_label: str = "Queued", message: str = "") -> dict[str, Any]:
        now = _utc_now()
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO background_jobs (job_id, job_type, status, progress_pct, stage_label, message, started_utc)
                VALUES (?, ?, 'queued', 5, ?, ?, ?)
                """,
                (job_id, job_type, stage_label, message, now),
            )
        return self.get_job(job_id) or {}

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        progress_pct: int | None = None,
        stage_label: str | None = None,
        message: str | None = None,
        error: str | None = None,
        finished: bool = False,
    ) -> dict[str, Any]:
        fields, vals = [], []
        if status is not None:
            fields.append("status = ?"); vals.append(status)
        if progress_pct is not None:
            fields.append("progress_pct = ?"); vals.append(max(0, min(100, int(progress_pct))))
        if stage_label is not None:
            fields.append("stage_label = ?"); vals.append(stage_label)
        if message is not None:
            fields.append("message = ?"); vals.append(message)
        if error is not None:
            fields.append("error = ?"); vals.append(error)
        if finished:
            fields.append("finished_utc = ?"); vals.append(_utc_now())
        if fields:
            vals.append(job_id)
            with self._lock, self.connect() as conn:
                conn.execute(f"UPDATE background_jobs SET {', '.join(fields)} WHERE job_id = ?", vals)
        return self.get_job(job_id) or {}

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM background_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM background_jobs ORDER BY started_utc DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- Diagnostics ----

    def stats(self) -> dict[str, Any]:
        with self.connect() as conn:
            journal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            ver = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
            counts = {
                tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                for tbl in ("shadow_forecasts", "simulation_scenarios", "api_request_events", "background_jobs")
            }
        size_kb = round(self.db_path.stat().st_size / 1024.0, 2) if self.db_path.exists() else 0.0
        return {
            "engine": "sqlite3",
            "sqlite_version": sqlite3.sqlite_version,
            "journal_mode": str(journal),
            "schema_version": int(ver or 0),
            "db_path": str(self.db_path.name),
            "db_size_kb": size_kb,
            "tables": counts,
        }


_db_instance: DatabaseStore | None = None
_db_lock = threading.Lock()


def get_db(base_dir: Path | None = None) -> DatabaseStore:
    """Return process-wide DatabaseStore singleton (honors HYDRO_DB_PATH override for testing)."""
    global _db_instance
    env_path = os.environ.get("HYDRO_DB_PATH", "").strip()
    target = Path(env_path) if env_path else ((base_dir or Path.cwd()) / "data" / "hydroaudit.db")
    with _db_lock:
        if _db_instance is None or _db_instance.db_path != target:
            _db_instance = DatabaseStore(target)
        return _db_instance
