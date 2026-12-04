import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def _isolate_request_log(tmp_path, monkeypatch):
    """Prevent pytest API calls from polluting production logs/requests.jsonl."""
    monkeypatch.setenv("HYDRO_LOG_PATH", str(tmp_path / "test_requests.jsonl"))
