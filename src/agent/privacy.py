"""
src/agent/privacy.py
Zero-Trust Privacy Shield: masks store product names, supplier identities, exact cash reserves,
and PII before any payload leaves the device to a cloud LLM, then re-hydrates locally.
"""

import re
from typing import Dict, Any, Tuple, List


class PrivacyShield:
    """Deterministic local tokenization, PII scrubbing, and re-hydration proxy."""

    @staticmethod
    def scrub_pii(text: str) -> str:
        """Redacts Sri Lankan phone numbers, email addresses, and NIC identifiers."""
        if not text:
            return ""
        cleaned = re.sub(r"(?:\+94|0)7\d{8}\b", "[PHONE_REDACTED]", text)
        cleaned = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[EMAIL_REDACTED]", cleaned)
        cleaned = re.sub(r"\b(?:\d{9}[VvXx]|\d{12})\b", "[ID_REDACTED]", cleaned)
        return cleaned

    @staticmethod
    def build_token_map(state: Dict[str, Any]) -> Tuple[Dict[str, str], Dict[str, str]]:
        """Builds deterministic forward and reverse token maps for products and suppliers."""
        forward_map: Dict[str, str] = {}
        reverse_map: Dict[str, str] = {}

        product_names: List[str] = []
        supplier_names: List[str] = []

        for collection_key in (
            "optimized_items",
            "deficits",
            "overstock_items",
            "expiry_alerts",
            "demand_trends",
            "profitability_report",
        ):
            for item in state.get(collection_key, []) or []:
                pname = item.get("product_name")
                if pname and str(pname) not in product_names:
                    product_names.append(str(pname))
                sname = item.get("supplier_name")
                if sname and str(sname) not in supplier_names:
                    supplier_names.append(str(sname))

        for q in state.get("supplier_quotes", []) or []:
            sname = q.get("supplier_name")
            if sname and str(sname) not in supplier_names:
                supplier_names.append(str(sname))

        for idx, pname in enumerate(product_names, start=1):
            token = f"ITEM_{idx:02d}"
            forward_map[pname] = token
            reverse_map[token] = pname

        for idx, sname in enumerate(supplier_names):
            letter = chr(ord("A") + (idx % 26))
            suffix = "" if idx < 26 else f"_{idx // 26}"
            token = f"SUPPLIER_{letter}{suffix}"
            forward_map[sname] = token
            reverse_map[token] = sname

        return forward_map, reverse_map

    @staticmethod
    def mask_text(text: str, forward_map: Dict[str, str]) -> str:
        """Scrubs PII and replaces known product/supplier names with anonymous tokens."""
        masked = PrivacyShield.scrub_pii(text)
        for real_val in sorted(forward_map.keys(), key=len, reverse=True):
            masked = re.sub(re.escape(real_val), forward_map[real_val], masked, flags=re.IGNORECASE)
        return masked

    @staticmethod
    def unmask_text(text: str, reverse_map: Dict[str, str]) -> str:
        """Restores anonymous tokens back to real product and supplier names locally."""
        restored = text or ""
        for token in sorted(reverse_map.keys(), key=len, reverse=True):
            restored = restored.replace(token, reverse_map[token])
        return restored

    @staticmethod
    def mask_state_for_llm(state: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str], Dict[str, str]]:
        """Produces a commercial-identity-free, cash-minimized state summary for cloud LLMs."""
        fwd, rev = PrivacyShield.build_token_map(state)

        sku_token_map: Dict[str, str] = {}
        for collection_key in (
            "optimized_items",
            "deficits",
            "overstock_items",
            "expiry_alerts",
            "demand_trends",
            "profitability_report",
        ):
            for entry in state.get(collection_key, []) or []:
                sku = entry.get("sku_id")
                pname = entry.get("product_name")
                if sku and pname and str(pname) in fwd:
                    sku_token_map[str(sku)] = fwd[str(pname)]

        def _item_token(entry: Dict[str, Any]) -> Any:
            pname = entry.get("product_name")
            if pname and str(pname) in fwd:
                return fwd[str(pname)]
            sku = entry.get("sku_id")
            if sku and str(sku) in sku_token_map:
                return sku_token_map[str(sku)]
            return sku

        budget = float(state.get("budget_lkr", 0.0) or 0.0)
        spent = float(state.get("total_allocated_cost", 0.0) or 0.0)
        util_pct = round((spent / budget) * 100.0, 1) if budget > 0 else 0.0

        masked_items = [
            {
                "item": _item_token(i),
                "supplier": fwd.get(str(i.get("supplier_name", "")), "SUPPLIER_X"),
                "units_ordered": i.get("units_ordered", 0),
                "moq": i.get("moq", 1),
            }
            for i in (state.get("optimized_items") or [])
        ]

        masked_deficits = [
            {
                "item": _item_token(d),
                "days_left": d.get("days_left"),
                "abc_tier": d.get("abc_tier"),
                "urgency": d.get("urgency"),
                "units_needed": d.get("units_needed"),
            }
            for d in (state.get("deficits") or [])[:8]
        ]

        masked_expiry = [
            {
                "item": _item_token(e),
                "days_to_expiry": e.get("days_to_expiry"),
                "recommended_discount_pct": e.get("recommended_discount_pct"),
                "alert_level": e.get("alert_level"),
            }
            for e in (state.get("expiry_alerts") or [])
        ]

        masked_trends = [
            {
                "item": _item_token(t),
                "wow_change_pct": t.get("wow_change_pct"),
                "trend_direction": t.get("trend_direction"),
                "forecast_7d_units": t.get("forecast_7d_units"),
                "forecast_30d_units": t.get("forecast_30d_units"),
            }
            for t in (state.get("demand_trends") or [])[:8]
        ]

        masked_profit = [
            {
                "item": _item_token(p),
                "profit_margin_pct": p.get("profit_margin_pct"),
                "is_low_profitability": p.get("is_low_profitability"),
            }
            for p in (state.get("profitability_report") or [])[:8]
        ]

        masked_overstock = [
            {
                "item": _item_token(o),
                "days_of_supply": o.get("days_of_supply"),
                "excess_units": o.get("excess_units"),
            }
            for o in (state.get("overstock_items") or [])
        ]

        masked_summary = {
            "budget_utilization_pct": f"{util_pct}% (0% overrun)",
            "allocated_items": masked_items,
            "deficits": masked_deficits,
            "overstock": masked_overstock,
            "expiry_alerts": masked_expiry,
            "demand_trends": masked_trends,
            "profitability": masked_profit,
        }
        return masked_summary, fwd, rev
