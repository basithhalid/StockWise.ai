"""
evals/deepeval_metrics.py
Deterministic offline DeepEval BaseMetric subclasses (zero LLM or network calls).
"""

from __future__ import annotations

from typing import Any, Dict, List

from evals.deepeval_judge import configure_deepeval_env

configure_deepeval_env()

from deepeval.metrics import BaseMetric  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402


class _OfflineBaseMetric(BaseMetric):
    """Shared deterministic offline BaseMetric scaffold."""

    def __init__(self, threshold: float = 1.0) -> None:
        self.threshold = threshold
        self.async_mode = False
        self.score = 0.0
        self.reason = ""
        self.success = False
        self.error = None

    async def a_measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        if self.error is not None:
            return False
        return bool(self.success)

    @staticmethod
    def _get_metadata(test_case: LLMTestCase) -> Dict[str, Any]:
        if hasattr(test_case, "metadata"):
            return dict(test_case.metadata or {})
        return dict(getattr(test_case, "additional_metadata", None) or {})


class ScenarioCheckRatioMetric(_OfflineBaseMetric):
    """Wraps deterministic scenario check counts into a DeepEval BaseMetric."""

    @property
    def __name__(self) -> str:
        return "ScenarioCheckRatio"

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        meta = self._get_metadata(test_case)
        passed = int(meta.get("checks_passed", 0))
        total = int(meta.get("checks_total", 0))
        err = meta.get("error")

        if err:
            self.score = 0.0
            self.reason = f"Scenario failed ({passed}/{total} checks): {err}"
        elif total <= 0:
            self.score = 0.0
            self.reason = "No scenario checks recorded."
        else:
            self.score = round(passed / total, 4)
            self.reason = f"Passed {passed}/{total} deterministic scenario checks."

        self.success = self.score >= self.threshold
        return self.score


class BudgetAndMOQMetric(_OfflineBaseMetric):
    """Verifies 0% budget overrun, non-empty integer allocations, and MOQ satisfaction."""

    @property
    def __name__(self) -> str:
        return "BudgetAndMOQCompliance"

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        meta = self._get_metadata(test_case)
        budget = float(meta.get("budget_lkr", 0.0))
        spent = float(meta.get("total_allocated_cost", 0.0))
        items: List[Dict[str, Any]] = list(meta.get("optimized_items") or [])

        checks = [
            ("non_empty_items", len(items) > 0),
            ("zero_budget_overrun", 0.0 < spent <= budget),
            (
                "positive_int_units",
                bool(items) and all(type(it.get("units_ordered")) is int and it["units_ordered"] > 0 for it in items),
            ),
            (
                "moq_satisfied",
                bool(items) and all(int(it.get("units_ordered", 0)) >= int(it.get("moq", 1)) for it in items),
            ),
        ]
        passed_count = sum(1 for _, ok in checks if ok)
        failed_names = [name for name, ok in checks if not ok]

        self.score = round(passed_count / len(checks), 4)
        if failed_names:
            self.reason = f"Failed constraints: {', '.join(failed_names)} (spent={spent}, budget={budget})."
        else:
            self.reason = f"All {len(checks)} budget & MOQ constraints satisfied (spent={spent}/{budget})."
        self.success = self.score >= self.threshold
        return self.score


class PrivacyComplianceMetric(_OfflineBaseMetric):
    """Verifies PrivacyShield masking, PII redaction markers, and local unmasking."""

    @property
    def __name__(self) -> str:
        return "PrivacyShieldCompliance"

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        meta = self._get_metadata(test_case)
        masked_payload = test_case.actual_output or ""
        sensitive_tokens: List[str] = list(meta.get("sensitive_tokens") or [])
        required_markers: List[str] = list(meta.get("required_markers") or [])
        unmasked_reply: str = str(meta.get("unmasked_reply") or "")
        expected_restored: List[str] = list(meta.get("expected_restored") or [])

        leaked = [tok for tok in sensitive_tokens if tok in masked_payload]
        missing_markers = [m for m in required_markers if m not in masked_payload]
        missing_restored = [r for r in expected_restored if r not in unmasked_reply]

        checks = [
            ("no_sensitive_leak", len(leaked) == 0),
            ("redaction_markers_present", len(missing_markers) == 0),
            ("local_unmask_restored", len(missing_restored) == 0),
        ]
        passed_count = sum(1 for _, ok in checks if ok)
        self.score = round(passed_count / len(checks), 4)

        issues: List[str] = []
        if leaked:
            issues.append(f"leaked={leaked}")
        if missing_markers:
            issues.append(f"missing_markers={missing_markers}")
        if missing_restored:
            issues.append(f"missing_restored={missing_restored}")
        self.reason = "; ".join(issues) if issues else "PrivacyShield masked all sensitive tokens and restored local names."
        self.success = self.score >= self.threshold
        return self.score


class RAGSupplierHitRateMetric(_OfflineBaseMetric):
    """Verifies SupplierRAG retrieval_context covers all expected supplier IDs and policy terms."""

    @property
    def __name__(self) -> str:
        return "RAGSupplierHitRate"

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        meta = self._get_metadata(test_case)
        expected_keywords: List[str] = list(meta.get("expected_keywords") or [])
        contexts: List[str] = list(test_case.retrieval_context or [])

        if not contexts or not expected_keywords:
            self.score = 0.0
            self.reason = "Missing retrieval_context or expected_keywords."
            self.success = False
            return self.score

        joined = "\n".join(contexts).lower()
        hits = [kw for kw in expected_keywords if kw.lower() in joined]
        missing = [kw for kw in expected_keywords if kw.lower() not in joined]

        self.score = round(len(hits) / len(expected_keywords), 4)
        self.reason = (
            f"Matched {len(hits)}/{len(expected_keywords)} expected policy terms."
            if not missing
            else f"Missing retrieved terms: {missing}."
        )
        self.success = self.score >= self.threshold
        return self.score
