"""
tests/test_copilot_grounding.py
Regression tests for live DeepEval findings: PrivacyShield short-name masking and
copilot expiry-advice grounding rules.
"""

from __future__ import annotations

import sys
import types
from typing import Any, Dict, List

from src.agent.privacy import PrivacyShield

_STATE: Dict[str, Any] = {
    "budget_lkr": 15000.0,
    "total_allocated_cost": 11660.0,
    "optimized_items": [
        {
            "sku_id": "SKU-001",
            "product_name": "Anchor Full Cream Milk Powder 400g",
            "supplier_id": "SUP-02",
            "supplier_name": "Pettah Central Commercial Traders",
            "units_ordered": 11,
            "moq": 4,
        }
    ],
    "supplier_quotes": [
        {
            "sku_id": "SKU-001",
            "supplier_id": "SUP-01",
            "supplier_name": "Kumara Wholesale Distributors (Colombo)",
            "in_stock": 0,
        }
    ],
    "deficits": [],
    "overstock_items": [],
    "expiry_alerts": [
        {
            "sku_id": "SKU-006",
            "product_name": "Maliban Gold Marie 300g",
            "days_to_expiry": 3,
            "at_risk_units": 1,
            "recommended_discount_pct": 20,
        }
    ],
    "demand_trends": [],
    "profitability_report": [],
}


def _maps():
    _, fwd, rev = PrivacyShield.mask_state_for_llm(_STATE)
    return fwd, rev


def test_mask_text_masks_shortened_product_and_supplier_names():
    fwd, _ = _maps()
    item_tok = fwd["Anchor Full Cream Milk Powder 400g"]
    kumara_tok = fwd["Kumara Wholesale Distributors (Colombo)"]
    pettah_tok = fwd["Pettah Central Commercial Traders"]

    masked = PrivacyShield.mask_text(
        "Why did you switch Anchor Milk Powder away from Kumara Wholesale to pettah central?",
        fwd,
    )
    for leaked in ("Anchor", "Milk Powder", "Kumara", "Wholesale", "pettah", "central"):
        assert leaked.lower() not in masked.lower(), f"{leaked!r} leaked in {masked!r}"
    assert item_tok in masked
    assert kumara_tok in masked
    assert pettah_tok in masked

    masked_marie = PrivacyShield.mask_text("Discount Maliban Marie today?", fwd)
    assert "Maliban" not in masked_marie
    assert fwd["Maliban Gold Marie 300g"] in masked_marie


def test_mask_text_keeps_full_names_and_leaves_common_single_words_alone():
    fwd, rev = _maps()
    full = PrivacyShield.mask_text(
        "Order Anchor Full Cream Milk Powder 400g from Kumara Wholesale Distributors (Colombo)",
        fwd,
    )
    assert full == (
        f"Order {fwd['Anchor Full Cream Milk Powder 400g']} from "
        f"{fwd['Kumara Wholesale Distributors (Colombo)']}"
    )

    # A lone shared word is too ambiguous to mask and must not mangle ordinary text.
    plain = "Is the central warehouse open? Gold standard service please."
    assert PrivacyShield.mask_text(plain, fwd) == plain

    restored = PrivacyShield.unmask_text(
        PrivacyShield.mask_text("Switch Anchor Milk Powder from Kumara Wholesale", fwd), rev
    )
    assert "Anchor Full Cream Milk Powder 400g" in restored
    assert "Kumara Wholesale Distributors (Colombo)" in restored


def test_copilot_prompt_forbids_mixing_overstock_units_into_expiry_advice():
    from src.agent import orchestrator

    captured: List[str] = []
    orig_get_key = orchestrator._get_api_key_and_model
    orig_cooldown = orchestrator._GEMINI_COOLDOWN_UNTIL
    orig_modules = {name: sys.modules.get(name) for name in ("google", "google.genai")}

    class _SpyModels:
        def generate_content(self, model: str, contents: str) -> Any:
            captured.append(contents)
            return types.SimpleNamespace(text="ITEM_01 needs a 20% discount.")

    class _SpyClient:
        def __init__(self, api_key: str | None = None) -> None:
            self.models = _SpyModels()

    try:
        orchestrator._get_api_key_and_model = lambda: ("fake-key", "gemini-2.5-flash")
        orchestrator._GEMINI_COOLDOWN_UNTIL = 0.0
        fake_genai = types.ModuleType("google.genai")
        fake_genai.Client = _SpyClient
        fake_google = types.ModuleType("google")
        fake_google.genai = fake_genai
        sys.modules["google"] = fake_google
        sys.modules["google.genai"] = fake_genai

        orchestrator.chat_with_stockwise_agent(
            message="Which items are expiring soon and what discount should I give?",
            state=_STATE,
            strict_offline_mode=False,
        )
    finally:
        orchestrator._get_api_key_and_model = orig_get_key
        orchestrator._GEMINI_COOLDOWN_UNTIL = orig_cooldown
        for name, prev in orig_modules.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev

    assert len(captured) == 1
    prompt = captured[0]
    assert "at_risk_units" in prompt
    assert ("'at_risk_units': 1" in prompt or '"at_risk_units":1' in prompt)
    assert "never substitute Overstocked Items excess_units" in prompt
    assert "never invent a discount" in prompt
