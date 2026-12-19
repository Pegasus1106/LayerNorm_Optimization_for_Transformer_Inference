import csv
import os
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tests"))

_ERROR_ROWS = []


@pytest.fixture(scope="session")
def error_log():
    """Collects per-case error statistics; written to CSV at session end."""
    return _ERROR_ROWS


def pytest_sessionfinish(session, exitstatus):
    if not _ERROR_ROWS:
        return
    path = os.environ.get("LN_ERROR_LOG")
    if not path:
        job = os.environ.get("SLURM_JOB_ID", "local")
        path = str(REPO_ROOT / "results" / "raw" / f"correctness_errors_{job}.csv")
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for row in _ERROR_ROWS:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(_ERROR_ROWS)
    print(f"\n[ln] wrote {len(_ERROR_ROWS)} error rows to {path}")
