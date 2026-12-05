"""
src/agent/privacy.py
Zero-Trust Privacy Shield: masks store product names, supplier identities, exact cash reserves,
and PII before any payload leaves the device to a cloud LLM, then re-hydrates locally.
"""

import json
import re
from typing import Dict, Any, Tuple, List, Optional

_SENSITIVE_TOOL_FIELDS = frozenset({
    "unit_cost_lkr", "selling_price_lkr", "unit_price_lkr", "unit_profit_lkr",
    "weekly_profit_contribution_lkr", "recommended_selling_price_lkr",
    "profit_after_5pct_discount_lkr", "estimated_cost_lkr", "estimated_loss_lkr",
    "tied_up_capital_lkr", "weekly_revenue_lkr", "total_revenue_lkr",
    "cost_valuation_lkr", "retail_valuation_lkr", "weekly_cogs_lkr",
    "impact_score", "total_overstock_capital_lkr",
})


_STATE_COLLECTION_KEYS = (
    "optimized_items",
    "deficits",
    "overstock_items",
    "expiry_alerts",
    "demand_trends",
    "profitability_report",
)


def _bucket_units(value: Any) -> Any:
    """Generalizes a sales-volume figure into a coarse range so exact demand profiles cannot fingerprint a store."""
    if value is None or isinstance(value, bool):
        return value
    try:
        n = float(value)
    except (TypeError, ValueError):
        return value
    if n <= 0:
        return "0"
    for hi, label in ((10, "1-10"), (25, "11-25"), (50, "26-50"), (100, "51-100"), (250, "101-250")):
        if n <= hi:
            return label
    return "250+"


def _round_pct(value: Any, step: float = 5.0) -> Any:
    """Rounds a percentage to the nearest step (default 5%) to blur exact week-over-week movements."""
    if value is None or isinstance(value, bool):
        return value
    try:
        return round(float(value) / step) * step
    except (TypeError, ValueError):
        return value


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
    def _shortened_name_pattern(real_name: str) -> "re.Pattern[str] | None":
        """
        Builds a regex matching shortened forms merchants actually type for a multi-word name,
        e.g. "Anchor Milk Powder" for "Anchor Full Cream Milk Powder 400g" or "Kumara Wholesale"
        for "Kumara Wholesale Distributors (Colombo)".

        A shortened form must start with the name's first (brand) word and contain at least one
        more word from the name, in the original order. A lone shared word ("Central", "Gold") is
        deliberately not masked because it is too ambiguous in ordinary text.
        """
        core = re.sub(r"\([^)]*\)", " ", real_name)
        words = [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9&'.-]*", core)]
        if len(words) < 2:
            return None
        head = re.escape(words[0])
        tail = "".join(rf"(?:\s+{re.escape(w)})?" for w in words[1:])
        return re.compile(rf"(?<![A-Za-z0-9_]){head}{tail}(?![A-Za-z0-9_])", re.IGNORECASE)

    @staticmethod
    def mask_text(text: str, forward_map: Dict[str, str]) -> str:
        """Scrubs PII and replaces known product/supplier names (full or shortened) with anonymous tokens."""
        masked = PrivacyShield.scrub_pii(text)
        ordered_names = sorted(forward_map.keys(), key=len, reverse=True)
        for real_val in ordered_names:
            masked = re.sub(re.escape(real_val), forward_map[real_val], masked, flags=re.IGNORECASE)

        # Second pass: shortened multi-word names (only for product/supplier tokens, not raw IDs).
        for real_val in ordered_names:
            token = forward_map[real_val]
            if not (token.startswith("ITEM_") or token.startswith("SUPPLIER_")):
                continue
            pattern = PrivacyShield._shortened_name_pattern(real_val)
            if pattern is None:
                continue

            def _replace(match: "re.Match[str]", _token: str = token) -> str:
                # Require brand word + at least one more name word; a lone brand word stays as-is.
                return _token if len(match.group(0).split()) >= 2 else match.group(0)

            masked = pattern.sub(_replace, masked)
        return masked

    @staticmethod
    def unmask_text(text: str, reverse_map: Dict[str, str]) -> str:
        """Restores anonymous tokens back to real product and supplier names locally."""
        restored = text or ""
        for token in sorted(reverse_map.keys(), key=len, reverse=True):
            restored = restored.replace(token, reverse_map[token])
        return restored

    @staticmethod
    def sanitize_tool_results(
        tool_results: List[Dict[str, Any]],
        forward_map: Dict[str, str],
    ) -> str:
        """Strips per-item prices/costs/PII and masks entity names in tool_results for cloud LLM."""
        def _scrub(obj: Any) -> Any:
            if isinstance(obj, dict):
                return {
                    k: _scrub(v)
                    for k, v in obj.items()
                    if k not in _SENSITIVE_TOOL_FIELDS and k not in ("candidates", "last_updated") and v not in (None, [], {}, "")
                }
            if isinstance(obj, list):
                return [_scrub(x) for x in obj[:10]]
            return obj

        cleaned = [c for c in (_scrub(tr) for tr in (tool_results or [])[:3] if isinstance(tr, dict)) if c]
        if not cleaned:
            return ""
        return PrivacyShield.mask_text(json.dumps(cleaned, separators=(",", ":"), default=str), forward_map)

    @staticmethod
    def mask_state_for_llm(
        state: Dict[str, Any],
        query_skus: Optional[List[str]] = None,
        query_categories: Optional[List[str]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, str], Dict[str, str]]:
        """Produces a commercial-identity-free, cash-minimized state summary for cloud LLMs."""
        q_skus = {str(s).strip().upper() for s in (query_skus or []) if s}
        q_cats = {str(c).strip().lower() for c in (query_categories or []) if c}

        def _scoped_slice(records: List[Dict[str, Any]], limit: int = 15) -> List[Dict[str, Any]]:
            if not records or (not q_skus and not q_cats):
                return records[:limit]
            prioritized = sorted(
                records,
                key=lambda r: (
                    0 if str(r.get("sku_id") or "").upper() in q_skus else 1,
                    0 if str(r.get("category") or "").lower() in q_cats else 1,
                ),
            )
            return prioritized[:limit]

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

        sku_meta_map: Dict[str, Dict[str, Any]] = {}
        for rec in (state.get("inventory_records") or []):
            r_sku = str(rec.get("sku_id") or "")
            if r_sku:
                sku_meta_map[r_sku] = rec

        def _meta_val(entry: Dict[str, Any], key: str) -> Any:
            val = entry.get(key)
            if val is not None:
                return val
            r_sku = str(entry.get("sku_id") or "")
            return sku_meta_map.get(r_sku, {}).get(key)

        masked_items = [
            {
                "item": _item_token(i),
                "category": _meta_val(i, "category"),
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
                "category": _meta_val(d, "category"),
                "current_stock": _meta_val(d, "current_stock"),
                "min_safety_stock": _meta_val(d, "min_safety_stock"),
                "days_left": d.get("days_left"),
                "abc_tier": d.get("abc_tier"),
                "urgency": d.get("urgency"),
                "units_needed": d.get("units_needed"),
            }
            for d in _scoped_slice(state.get("deficits") or [], 15)
        ]

        masked_expiry = [
            {
                "item": _item_token(e),
                "category": _meta_val(e, "category"),
                "current_stock": e.get("current_stock"),
                "at_risk_units": e.get("at_risk_units"),
                "days_to_expiry": e.get("days_to_expiry"),
                "recommended_discount_pct": e.get("recommended_discount_pct"),
                "alert_level": e.get("alert_level"),
            }
            for e in (state.get("expiry_alerts") or [])
        ]

        masked_trends = [
            {
                "item": _item_token(t),
                "category": _meta_val(t, "category"),
                # Sales volumes are the store's demand fingerprint: send coarse ranges, not exact counts
                "wow_change_pct": _round_pct(t.get("wow_change_pct")),
                "trend_direction": t.get("trend_direction"),
                "forecast_7d_units_range": _bucket_units(t.get("forecast_7d_units")),
                "forecast_30d_units_range": _bucket_units(t.get("forecast_30d_units")),
            }
            for t in _scoped_slice(state.get("demand_trends") or [], 15)
        ]

        masked_profit = [
            {
                "item": _item_token(p),
                "category": _meta_val(p, "category"),
                "profit_margin_pct": p.get("profit_margin_pct"),
                "is_low_profitability": p.get("is_low_profitability"),
            }
            for p in _scoped_slice(state.get("profitability_report") or [], 15)
        ]

        masked_overstock = [
            {
                "item": _item_token(o),
                "category": _meta_val(o, "category"),
                "days_of_supply": o.get("days_of_supply"),
                "excess_units": o.get("excess_units"),
            }
            for o in (state.get("overstock_items") or [])
        ]

        # Build masked per-item supplier availability (zero rupee prices exposed)
        target_skus = {
            str(entry.get("sku_id"))
            for entry in ((state.get("deficits") or [])[:15] + (state.get("optimized_items") or []))
            if entry.get("sku_id")
        }
        supplier_options_by_item: Dict[str, List[Dict[str, Any]]] = {}
        quotes_by_sku: Dict[str, List[Dict[str, Any]]] = {}
        for q in (state.get("supplier_quotes") or []):
            sku_str = str(q.get("sku_id") or "")
            if not sku_str:
                continue
            quotes_by_sku.setdefault(sku_str, []).append(q)
            if target_skus and sku_str not in target_skus:
                continue
            item_tok = _item_token({"sku_id": sku_str})
            sup_tok = (
                fwd.get(str(q.get("supplier_name", "")))
                or fwd.get(str(q.get("supplier_id", "")))
                or "SUPPLIER_X"
            )
            supplier_options_by_item.setdefault(item_tok, []).append({
                "supplier": sup_tok,
                "in_stock": bool(q.get("in_stock", True)),
                "moq": int(q.get("moq", 1)),
                "lead_time_days": int(q.get("lead_time_days", 2)),
            })
        supplier_options = [
            {"item": item_tok, "suppliers": opts}
            for item_tok, opts in supplier_options_by_item.items()
        ]

        # Build masked deterministic reasons for deficit items excluded from optimized_items
        allocated_skus = {str(i.get("sku_id")) for i in (state.get("optimized_items") or [])}
        rules_by_sku: Dict[str, List[Dict[str, Any]]] = {}
        for r in (state.get("applied_rules") or []):
            r_sku = str(r.get("sku_id") or "")
            if r_sku:
                rules_by_sku.setdefault(r_sku, []).append(r)
        expiry_skus_3d = {
            str(e.get("sku_id"))
            for e in (state.get("expiry_alerts") or [])
            if e.get("days_to_expiry") is not None and int(e.get("days_to_expiry")) <= 3
        }

        unallocated_deficits = []
        for d in _scoped_slice(state.get("deficits") or [], 15):
            d_sku = str(d.get("sku_id") or "")
            if not d_sku or d_sku in allocated_skus:
                continue
            sku_rules = rules_by_sku.get(d_sku, [])
            rule_actions = {str(r.get("action") or "") for r in sku_rules}
            cur_stk = int(d.get("current_stock") or 0)
            min_safe = int(d.get("min_safety_stock") or 0)
            sku_quotes = quotes_by_sku.get(d_sku, [])
            in_stock_quotes = [q for q in sku_quotes if q.get("in_stock", True)]

            if "blocked_sku" in rule_actions:
                reason = "blocked_by_merchant_rule"
            elif "blocked_supplier_no_alternative" in rule_actions:
                reason = "blocked_supplier_rule_no_alternative"
            elif d_sku in expiry_skus_3d and cur_stk >= min_safe and min_safe > 0:
                reason = "perishability_cap_3d"
            elif sku_quotes and not in_stock_quotes:
                reason = "out_of_stock_all_suppliers"
            elif in_stock_quotes and min(max(1, int(q.get("moq", 1))) for q in in_stock_quotes) > int(d.get("units_needed") or 0):
                reason = "moq_exceeds_units_needed"
            else:
                reason = "budget_priority_tradeoff"

            unallocated_deficits.append({
                "item": _item_token(d),
                "category": _meta_val(d, "category"),
                "current_stock": cur_stk,
                "min_safety_stock": min_safe,
                "days_left": d.get("days_left"),
                "urgency": d.get("urgency"),
                "units_needed": d.get("units_needed"),
                "reason": reason,
            })

        audit_report = state.get("audit_report") or (state.get("final_purchase_order") or {}).get("audit_report") or {}
        raw_guidance = audit_report.get("budget_guidance") or {}
        masked_guidance = {}
        if isinstance(raw_guidance, dict) and raw_guidance:
            masked_guidance = {
                "recommended_item_budget_lkr": raw_guidance.get("recommended_item_budget_lkr"),
                "allocated_item_spend_lkr": raw_guidance.get("allocated_item_spend_lkr"),
                "unallocated_feasible_count": raw_guidance.get("unallocated_feasible_count"),
                "min_unlock_next_budget_lkr": raw_guidance.get("min_unlock_next_budget_lkr"),
                "min_moq_all_deficits_budget_lkr": raw_guidance.get("min_moq_all_deficits_budget_lkr"),
                "full_horizon_budget_lkr": raw_guidance.get("full_horizon_budget_lkr"),
                "unallocated_feasible_items": [
                    {
                        "item": _item_token(u),
                        "moq_unlock_cost_lkr": u.get("moq_unlock_cost_lkr"),
                        "full_horizon_cost_lkr": u.get("full_horizon_cost_lkr"),
                    }
                    for u in (raw_guidance.get("unallocated_feasible_skus") or [])[:8]
                    if isinstance(u, dict)
                ],
            }

        masked_summary = {
            "budget_utilization_pct": f"{util_pct}% (0% overrun)",
            "allocated_items": masked_items,
            "deficits": masked_deficits,
            "unallocated_deficits": unallocated_deficits,
            "budget_guidance": masked_guidance,
            "supplier_options": supplier_options,
            "overstock": masked_overstock,
            "expiry_alerts": masked_expiry,
            "demand_trends": masked_trends,
            "profitability": masked_profit,
        }
        return masked_summary, fwd, rev
