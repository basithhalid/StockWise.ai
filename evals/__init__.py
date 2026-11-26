"""
evals package
Offline deterministic Golden-Trajectory Eval Suite for StockWise AI.
"""

from typing import Any

__all__ = ["run_golden_eval_suite", "main"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from evals import runner

        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
