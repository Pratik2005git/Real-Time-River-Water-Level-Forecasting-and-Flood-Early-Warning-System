import importlib.util
import io
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("dl", Path(__file__).resolve().parent.parent / "tools" / "cnrfc_downloader.py")
dl = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(dl)


def make_zip(name_zip, inner=None, header="GMT,HEAC1,GUEC1", first=None):
    import datetime as d
    inner = inner or name_zip[:-4] + ".csv"
    if first is None:                                              # real files start 5 days (observed part) before the cycle time
        first = (d.datetime.strptime(name_zip[:10], "%Y%m%d%H") - d.timedelta(days=5)).strftime("%Y-%m-%d %H:%M:%S")
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr(inner, f"{header}\n,QINE,SSTG\n{first},1.0,20.0\n2025-02-01 13:00:00,1.0,20.1\n2025-02-01 14:00:00,1.0,20.2\n")
    return b.getvalue()


class Handler(BaseHTTPRequestHandler):
    mode = "good"

    def log_message(self, *a): pass

    def do_GET(self):
        p = self.path
        if p.startswith("/csv/"):
            name = p.split("/")[-1]
            if Handler.mode == "bug_always_humboldt":                    # reproduces the original failure
                body = make_zip("2026112612_Humboldt_csv_export.zip", header="GMT,MHSN2", first="2026-11-21 12:00:00")
            elif Handler.mode == "html":
                body = b"<!DOCTYPE html><html>error</html>"
            elif "2025020112" in name or Handler.mode == "good":
                body = make_zip(name)
            else:
                self.send_response(404); self.end_headers(); return
            self.send_response(200); self.end_headers(); self.wfile.write(body); return
        if p.startswith("/archive/2025/Feb/RNOHD0RSA/"):
            if p.endswith("/"):
                self.send_response(200); self.end_headers()
                self.wfile.write(b'<a href="../">up</a><a href="RNOHD0RSA.20250205.1200z">a</a><a href="RNOHD0RSA.20250210.1200z">b</a><a href="other.txt">c</a>'); return
            self.send_response(200); self.end_headers(); self.wfile.write(b"basin qpf text " * 10); return
        self.send_response(404); self.end_headers()


@pytest.fixture
def server(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), Handler); threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(dl, "BASE", f"http://127.0.0.1:{srv.server_port}"); yield Handler; srv.shutdown()


def test_good_files_are_kept(server, tmp_path):
    Handler.mode = "good"
    rep = dl.run_deterministic([(__import__("datetime").date(2025, 2, 1), __import__("datetime").date(2025, 2, 1))], tmp_path, 0)
    assert [r["status"] for r in rep] == ["downloaded"] * 4 and len(list(tmp_path.glob("*.zip"))) == 4


def test_original_bug_is_caught_every_file_rejected_and_nothing_saved(server, tmp_path):
    Handler.mode = "bug_always_humboldt"
    import datetime as d
    rep = dl.run_deterministic([(d.date(2025, 2, 1), d.date(2025, 2, 2))], tmp_path, 0)
    assert all(r["status"] == "REJECTED" and "Humboldt" in r["reason"] for r in rep) and len(rep) == 8
    assert list(tmp_path.glob("*.zip")) == []


def test_html_error_page_and_missing_files(server, tmp_path):
    import datetime as d
    Handler.mode = "html"; rep = dl.run_deterministic([(d.date(2025, 2, 1), d.date(2025, 2, 1))], tmp_path, 0)
    assert all(r["status"] == "REJECTED" and "not a zip" in r["reason"] for r in rep)
    Handler.mode = "404"; rep = dl.run_deterministic([(d.date(2025, 2, 3), d.date(2025, 2, 3))], tmp_path, 0)
    assert all(r["status"] == "not_available" for r in rep)


def test_previously_saved_bad_file_is_removed_not_trusted(server, tmp_path):
    import datetime as d
    bad = tmp_path / "2025020100_RussianNapa_csv_export.zip"; bad.write_bytes(make_zip("2026112612_Humboldt_csv_export.zip", header="GMT,MHSN2"))
    Handler.mode = "good"; rep = dl.run_deterministic([(d.date(2025, 2, 1), d.date(2025, 2, 1))], tmp_path, 0)
    assert rep[0]["status"] == "downloaded"                                     # replaced by a valid download


def test_validator_rules():
    n = "2025020112_RussianNapa_csv_export.zip"
    assert dl.validate_deterministic(make_zip(n), n)[0]
    assert not dl.validate_deterministic(make_zip(n, header="GMT,HEAC1"), n)[0]                     # no GUEC1
    assert not dl.validate_deterministic(make_zip(n, first="2025-02-05 12:00:00"), n)[0]            # wrong time span for this cycle
    assert not dl.validate_deterministic(make_zip(n, inner="2025020112_Humboldt_csv_export.csv"), n)[0]


def test_qpf_listing_filters_by_date_range(server, tmp_path):
    import datetime as d
    rep = dl.run_qpf("RNOHD0RSA", "RNOHD0RSA", d.date(2025, 2, 5), d.date(2025, 2, 5), tmp_path, 0)
    assert [r["file"] for r in rep] == ["RNOHD0RSA.20250205.1200z"] and (tmp_path / "RNOHD0RSA.20250205.1200z").exists()
    rep = dl.run_qpf("RNOHD0RSA", "wrongdir", d.date(2025, 2, 5), d.date(2025, 2, 5), tmp_path, 0)
    assert rep[0]["status"] == "need_product_dir"
