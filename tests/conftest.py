"""
tests/conftest.py
Ensures pytest never reads or writes workspace stockwise.db or stockwise_checkpoints.db even at import time.
"""

import os
import tempfile

_SESSION_TMP_DIR = tempfile.TemporaryDirectory(prefix="stockwise_pytest_")
os.environ.setdefault("STOCKWISE_DB_PATH", os.path.join(_SESSION_TMP_DIR.name, "session_stockwise.db"))
os.environ.setdefault(
    "STOCKWISE_CHECKPOINT_DB_PATH",
    os.path.join(_SESSION_TMP_DIR.name, "session_checkpoints.db"),
)


def pytest_unconfigure(config):
    try:
        from src.agent import runner
        conn = getattr(runner._SHARED_CHECKPOINTER, "conn", None)
        if conn is not None:
            conn.close()
    except Exception:
        pass
    try:
        _SESSION_TMP_DIR.cleanup()
    except Exception:
        pass
