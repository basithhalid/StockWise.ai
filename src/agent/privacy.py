"""
src/agent/privacy.py
Zero-Trust Privacy Shield: masks store product names, supplier identities, exact cash reserves,
and PII before any payload leaves the device to a cloud LLM, then re-hydrates locally.
"""

import re
from typing import Dict, Any, Tuple, List


_STATE_COLLECTION_KEYS = (
    "optimized_items",
    "deficits",
    "overstock_items",
    "expiry_alerts",
    "demand_trends",
    "profitability_report",
)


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
        """Builds deterministic forward and reverse token maps for products, SKUs, and suppliers."""
        forward_map: Dict[str, str] = {}
        reverse_map: Dict[str, str] = {}

        product_names: List[str] = []
        supplier_names: List[str] = []
        sku_to_pname: Dict[str, str] = {}
        sku_ids: List[str] = []
        sup_id_to_sname: Dict[str, str] = {}
        sup_ids: List[str] = []

        for collection_key in _STATE_COLLECTION_KEYS:
            for item in state.get(collection_key, []) or []:
                pname = item.get("product_name")
                sku_id = item.get("sku_id")
                if pname:
                    pname_str = str(pname)
                    if pname_str not in product_names:
                        product_names.append(pname_str)
                    if sku_id:
                        sku_to_pname.setdefault(str(sku_id), pname_str)
                if sku_id:
                    sku_str = str(sku_id)
                    if sku_str not in sku_ids:
                        sku_ids.append(sku_str)

                sname = item.get("supplier_name")
                sup_id = item.get("supplier_id")
                if sname:
                    sname_str = str(sname)
                    if sname_str not in supplier_names:
                        supplier_names.append(sname_str)
                    if sup_id:
                        sup_id_to_sname.setdefault(str(sup_id), sname_str)
                if sup_id:
                    sup_str = str(sup_id)
                    if sup_str not in sup_ids:
                        sup_ids.append(sup_str)

        for q in state.get("supplier_quotes", []) or []:
            sname = q.get("supplier_name")
            sup_id = q.get("supplier_id")
            sku_id = q.get("sku_id")
            if sname:
                sname_str = str(sname)
                if sname_str not in supplier_names:
                    supplier_names.append(sname_str)
                if sup_id:
                    sup_id_to_sname.setdefault(str(sup_id), sname_str)
            if sup_id and str(sup_id) not in sup_ids:
                sup_ids.append(str(sup_id))
            if sku_id and str(sku_id) not in sku_ids:
                sku_ids.append(str(sku_id))

        item_idx = 1
        for pname in product_names:
            token = f"ITEM_{item_idx:02d}"
            item_idx += 1
            forward_map[pname] = token
            reverse_map[token] = pname

        for sku_str in sku_ids:
            mapped_pname = sku_to_pname.get(sku_str)
            if mapped_pname and mapped_pname in forward_map:
                forward_map[sku_str] = forward_map[mapped_pname]
            elif sku_str not in forward_map:
                token = f"ITEM_{item_idx:02d}"
                item_idx += 1
                forward_map[sku_str] = token
                reverse_map[token] = sku_str

        def _supplier_token(idx: int) -> str:
            letter = chr(ord("A") + (idx % 26))
            suffix = "" if idx < 26 else f"_{idx // 26}"
            return f"SUPPLIER_{letter}{suffix}"

        sup_idx = 0
        for sname in supplier_names:
            token = _supplier_token(sup_idx)
            sup_idx += 1
            forward_map[sname] = token
            reverse_map[token] = sname

        for sup_str in sup_ids:
            mapped_sname = sup_id_to_sname.get(sup_str)
            if mapped_sname and mapped_sname in forward_map:
                forward_map[sup_str] = forward_map[mapped_sname]
            elif sup_str not in forward_map:
                token = _supplier_token(sup_idx)
                sup_idx += 1
                forward_map[sup_str] = token
                reverse_map[token] = sup_str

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
        for collection_key in _STATE_COLLECTION_KEYS:
            for entry in state.get(collection_key, []) or []:
                sku = entry.get("sku_id")
                pname = entry.get("product_name")
                if sku and pname and str(pname) in fwd:
                    sku_token_map[str(sku)] = fwd[str(pname)]

        def _item_token(entry: Dict[str, Any]) -> str:
            pname = entry.get("product_name")
            if pname and str(pname) in fwd:
                return fwd[str(pname)]
            sku = entry.get("sku_id")
            if sku:
                sku_str = str(sku)
                if sku_str in sku_token_map:
                    return sku_token_map[sku_str]
                if sku_str in fwd:
                    return fwd[sku_str]
                return sku_token_map.setdefault(
                    sku_str, f"ITEM_UNMAPPED_{len(sku_token_map) + 1:02d}"
                )
            return "ITEM_UNKNOWN"

        budget = float(state.get("budget_lkr", 0.0) or 0.0)
        spent = float(state.get("total_allocated_cost", 0.0) or 0.0)
        util_pct = round((spent / budget) * 100.0, 1) if budget > 0 else 0.0

        masked_items = [
            {
                "item": _item_token(i),
                "supplier": (
                    fwd.get(str(i.get("supplier_name", "")))
                    or fwd.get(str(i.get("supplier_id", "")))
                    or "SUPPLIER_X"
                ),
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
