"""
src/forecasting/optimizer.py
Deterministic Bounded Knapsack Budget Optimizer using SciPy / PuLP logic.
Guarantees 0% budget overruns and supports exact unit adjustments (e.g., 'reduce sugar by 2 units',
'add 5 units of dhal', 'set milk to 4') during Human-in-the-Loop replanning.
"""

import math
import re
from difflib import SequenceMatcher
from typing import List, Dict, Any, Optional, Tuple
from scipy.optimize import milp, LinearConstraint, Bounds
import numpy as np


_PRODUCT_STOP_WORDS = {
    "full", "cream", "super", "gold", "care", "special", "mixed", "fruit",
    "400g", "1kg", "5kg", "500g", "300g", "100g", "200g", "100s", "units", "unit"
}

_SUPPLIER_GENERIC_TOKENS = {
    "wholesale", "distributors", "distributor", "commercial", "traders",
    "trader", "colombo", "ltd", "pvt", "inc", "supplies", "supply", "co"
}


def _build_product_tokens(product_name: str, sku_id: str) -> List[str]:
    """Extracts meaningful lowercase product keywords plus the SKU ID."""
    tokens = [
        t for t in re.split(r"\W+", product_name.lower())
        if len(t) >= 3 and t not in _PRODUCT_STOP_WORDS
    ]
    tokens.append(sku_id.lower())
    return tokens


def _split_feedback_clauses(feedback: str) -> List[str]:
    """Splits multi-clause merchant feedback deterministically."""
    return [
        c.strip()
        for c in re.split(r"[,;\n]+|(?:\band\b)|(?:\bbut\b)", feedback.lower())
        if c and c.strip()
    ]


def _token_matches_clause(product_tokens: List[str], clause: str) -> bool:
    """
    Matches product keywords against a user feedback clause using word boundaries,
    tolerating minor typos on longer keywords (e.g. 'whote sugar').
    """
    clause_words = [w for w in re.split(r"\W+", clause.lower()) if len(w) >= 3]
    for pt in product_tokens:
        if re.search(rf"\b{re.escape(pt)}\b", clause):
            return True
        if len(pt) >= 5:
            for cw in clause_words:
                if len(cw) >= 5 and SequenceMatcher(None, pt, cw).ratio() >= 0.80:
                    return True
    return False


def _unique_suppliers(supplier_quotes: Optional[List[Dict[str, Any]]]) -> List[Tuple[str, str]]:
    """Extracts a deduplicated list of (supplier_id, supplier_name) pairs."""
    suppliers_seen: Dict[str, str] = {}
    for q in (supplier_quotes or []):
        sup_id = str(q.get("supplier_id") or "").strip()
        if sup_id and sup_id not in suppliers_seen:
            suppliers_seen[sup_id] = str(q.get("supplier_name") or "").strip()
    return list(suppliers_seen.items())


def _analyze_supplier_clause(
    clause_lower: str,
    suppliers: List[Tuple[str, str]],
) -> Tuple[bool, Optional[str], bool, bool]:
    """
    Detects whether a clause expresses supplier preference/avoidance (e.g. 'prefer Pettah Central for Eggs',
    'block SUP-01 for Rice', 'block Unknown Traders for White Sugar') rather than a SKU-level action.
    """
    has_pref_verb = bool(re.search(r"\b(?:prefer|always\s+use)\b", clause_lower))
    has_avoid_verb = bool(re.search(r"\b(?:avoid|never\s+use|block)\b", clause_lower))
    has_supplier_for = bool(
        re.search(r"\b(?:prefer|always\s+use|avoid|never\s+use|block)\s+.+?\s+\bfor\b\s+", clause_lower)
    )
    matched_supplier_id = (
        _match_supplier_in_clause(clause_lower, suppliers)
        if (has_pref_verb or has_avoid_verb)
        else None
    )
    is_supplier_scoped = bool(matched_supplier_id) or has_supplier_for
    return is_supplier_scoped, matched_supplier_id, has_pref_verb, has_avoid_verb


def _feedback_targets_qty_override(
    product_name: str,
    sku_id: str,
    feedback: Optional[str],
    suppliers: Optional[List[Tuple[str, str]]] = None,
) -> bool:
    """
    Returns True only if explicit one-off feedback requests a non-removal quantity/inclusion
    override for this SKU (ignoring supplier-scoped phrases and SKU removal phrases).
    """
    if not feedback or feedback.strip().lower() in ("", "invalid feedback"):
        return False
    tokens = _build_product_tokens(product_name, sku_id)
    remove_pattern = r"\b(?:remove|exclude|skip|without|cancel|zero|never\s+order|block)\b|\bno\s+"
    sup_list = suppliers or []

    for clause in _split_feedback_clauses(feedback):
        is_supplier_scoped, _, _, _ = _analyze_supplier_clause(clause, sup_list)
        if is_supplier_scoped:
            continue
        if not (re.search(rf"\b{re.escape(sku_id.lower())}\b", clause) or _token_matches_clause(tokens, clause)):
            continue
        num_match = re.search(r"(?<!-)\b(\d+)\b(?!-)", clause)
        num_val = int(num_match.group(1)) if num_match else None
        if re.search(remove_pattern, clause) and (num_val is None or num_val == 0):
            continue
        return True
    return False


def _match_supplier_in_clause(clause_lower: str, suppliers: List[Tuple[str, str]]) -> Optional[str]:
    """Matches a supplier ID or supplier name inside a feedback clause."""
    clause_words = [w for w in re.split(r"\W+", clause_lower) if len(w) >= 3]
    best_sup_id: Optional[str] = None
    best_score = 0

    for sup_id, sup_name in suppliers:
        score = 0
        if sup_id and re.search(rf"\b{re.escape(sup_id.lower())}\b", clause_lower):
            score += 10

        raw_words = [w for w in re.split(r"\W+", sup_name.lower()) if len(w) >= 3]
        specific_words = [w for w in raw_words if w not in _SUPPLIER_GENERIC_TOKENS]
        target_words = specific_words or raw_words

        for sw in target_words:
            if sw in clause_words or any(SequenceMatcher(None, sw, cw).ratio() >= 0.85 for cw in clause_words):
                score += 3 if sw in specific_words else 1

        for gw in raw_words:
            if gw in _SUPPLIER_GENERIC_TOKENS and gw in clause_words:
                score += 1

        if score > best_score:
            best_score = score
            best_sup_id = sup_id

    return best_sup_id if best_score >= 3 else None


def extract_standing_rules_from_feedback(
    feedback: str,
    inventory_records: List[Dict[str, Any]],
    supplier_quotes: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Deterministically parses standing per-SKU procurement rules from merchant feedback
    without calling any cloud LLM.
    """
    if not feedback or feedback.strip().lower() in ("", "invalid feedback"):
        return []

    suppliers = _unique_suppliers(supplier_quotes)

    sku_catalog: List[Tuple[str, List[str]]] = []
    for rec in inventory_records:
        sku_id = str(rec.get("sku_id") or "").strip()
        if not sku_id:
            continue
        tokens = _build_product_tokens(str(rec.get("product_name") or ""), sku_id)
        sku_catalog.append((sku_id, tokens))

    rules_by_sku: Dict[str, Dict[str, Any]] = {}

    for clause in _split_feedback_clauses(feedback):
        is_supplier_scoped, matched_supplier_id, has_pref_verb, has_avoid_verb = _analyze_supplier_clause(
            clause, suppliers
        )

        # Restrict SKU search to the 'for <product>' target when a supplier clause specifies one
        sku_search_text = clause
        if is_supplier_scoped:
            for_match = re.search(r"\bfor\s+(.+)$", clause)
            if for_match:
                sku_search_text = for_match.group(1).strip()

        matched_skus = [
            sku_id
            for sku_id, tokens in sku_catalog
            if re.search(rf"\b{re.escape(sku_id.lower())}\b", sku_search_text)
            or _token_matches_clause(tokens, sku_search_text)
        ]
        if not matched_skus and sku_search_text != clause and matched_supplier_id:
            matched_skus = [
                sku_id
                for sku_id, tokens in sku_catalog
                if re.search(rf"\b{re.escape(sku_id.lower())}\b", clause)
                or _token_matches_clause(tokens, clause)
            ]
        if not matched_skus:
            continue

        cap_match = re.search(
            r"\b(?:cap|limit|max(?:imum)?|no\s+more\s+than|at\s+most)\b.*?(?<!-)\b(\d+)\b(?!-)",
            clause,
        )
        cap_qty: Optional[int] = int(cap_match.group(1)) if cap_match else None

        is_sku_block = bool(re.search(r"\b(?:never\s+order|exclude|remove)\b", clause)) or (
            bool(re.search(r"\bblock\b", clause)) and not is_supplier_scoped
        )
        if cap_qty == 0:
            is_sku_block = True
            cap_qty = None

        has_supplier_action = bool(matched_supplier_id and (has_pref_verb or has_avoid_verb))
        has_cap_action = cap_qty is not None and cap_qty > 0
        if not (is_sku_block or has_cap_action or has_supplier_action):
            continue

        for sku_id in matched_skus:
            entry = rules_by_sku.setdefault(
                sku_id,
                {
                    "sku_id": sku_id,
                    "max_order_qty": None,
                    "blocked_sku": False,
                    "preferred_supplier_id": None,
                    "blocked_supplier_id": None,
                    "notes": feedback.strip(),
                    "enabled": True,
                },
            )
            if is_sku_block:
                entry["blocked_sku"] = True
            if has_cap_action:
                entry["max_order_qty"] = cap_qty
            if has_supplier_action:
                if has_pref_verb:
                    entry["preferred_supplier_id"] = matched_supplier_id
                elif has_avoid_verb:
                    entry["blocked_supplier_id"] = matched_supplier_id

    return list(rules_by_sku.values())


def _apply_feedback_constraints(
    product_name: str,
    sku_id: str,
    base_weight: float,
    base_max_units: int,
    current_ordered_qty: int,
    feedback: Optional[str],
    suppliers: Optional[List[Tuple[str, str]]] = None,
) -> Tuple[float, int, int]:
    """
    Translates natural-language merchant replanning instructions into MILP priority weights and
    exact (min_units, max_units) bounds:
    - 'reduce white sugar by 2 units' -> locks/caps sugar at max(0, current_ordered_qty - 2)
    - 'add 5 units of dhal' -> boosts weight and targets current_ordered_qty + 5
    - 'set sugar to 40 units' -> caps/targets 40 units
    - 'remove sugar' / 'never order sugar' / 'block sugar' -> (0, 0)
    """
    if not feedback or feedback.strip().lower() in ("", "invalid feedback"):
        return base_weight, 0, base_max_units

    tokens = _build_product_tokens(product_name, sku_id)
    clauses = _split_feedback_clauses(feedback)
    sup_list = suppliers or []
    remove_pattern = r"\b(?:remove|exclude|skip|no|without|cancel|zero|never\s+order|block)\b"
    cap_pattern = r"\b(?:no\s+more\s+than|max(?:imum)?|cap|limit|at\s+most)\b"
    reduce_pattern = r"\b(?:reduce|less|cut|lower|decrease|minus|subtract|drop|trim)\b"
    set_pattern = r"\b(?:set|make|only|exactly)\b"
    boost_pattern = r"\b(?:add|more|prioritize|increase|include|prefer|focus|extra|boost|buy|plus)\b"

    weight = base_weight
    min_units = 0
    max_units = base_max_units
    ref_qty = current_ordered_qty if current_ordered_qty > 0 else base_max_units

    for clause in clauses:
        is_supplier_scoped, _, _, _ = _analyze_supplier_clause(clause, sup_list)
        if is_supplier_scoped:
            continue
        if not _token_matches_clause(tokens, clause):
            continue

        # Check for an explicit standalone number (ignore digits inside hyphenated codes like SKU-002 / SUP-01)
        num_match = re.search(r"(?<!-)\b(\d+)\b(?!-)", clause)
        num_val = int(num_match.group(1)) if num_match else None

        # 1. Complete removal ('remove sugar', 'never order sugar', 'block sugar', '0 sugar')
        if re.search(remove_pattern, clause) and (num_val is None or num_val == 0):
            return weight * 0.01, 0, 0

        # 2. Explicit upper-bound cap ('no more than 8 sugar', 'max 8 sugar', 'cap sugar at 8', 'at most 8 sugar')
        if re.search(cap_pattern, clause) and num_val is not None:
            return weight, 0, min(base_max_units, num_val)

        # 3. Reduction ('reduce white sugar by 2 units' or 'reduce wheat flour')
        if re.search(reduce_pattern, clause):
            if num_val is not None:
                # Exact unit reduction from the currently ordered quantity
                target_qty = max(0, ref_qty - num_val)
                # Keep high priority weight on the remaining units so MILP keeps exactly target_qty
                return weight * 5.0, 0, target_qty
            else:
                # General reduction without a number -> cut current allocation in half
                target_qty = max(0, int(ref_qty * 0.5)) if current_ordered_qty > 0 else max(1, int(base_max_units * 0.35))
                return weight * 0.25, 0, target_qty

        # 4. Exact target ('set sugar to 40 units' or 'only 10 sugar')
        if re.search(set_pattern, clause) and num_val is not None:
            return weight * 8.0, 0, num_val

        # 5. Addition / Priority Boost ('add 5 units of dhal', 'increase dhal by 3', or 'add more dhal')
        if re.search(boost_pattern, clause):
            if num_val is not None:
                # If 'to N' was phrased as 'increase dhal to 20', set target to N; if 'by N' or 'add N', add N to current_ordered_qty
                if re.search(r"\bto\s+" + str(num_val) + r"\b", clause):
                    target_qty = num_val
                else:
                    target_qty = current_ordered_qty + num_val
                return weight * 10.0, 0, max(target_qty, 1)
            else:
                return weight * 8.0, 0, max(base_max_units, current_ordered_qty + 10)

        # 5. Fallback if product + number mentioned ('sugar 50')
        if num_val is not None:
            return weight * 8.0, 0, num_val

        weight *= 6.0

    return weight, min_units, max_units


def optimize_purchasing_plan(
        budget_lkr: float,
        deficits: List[Dict[str, Any]],
        supplier_quotes: List[Dict[str, Any]],
        merchant_feedback: Optional[str] = None,
        previous_allocations: Optional[List[Dict[str, Any]]] = None,
        expiry_alerts: Optional[List[Dict[str, Any]]] = None,
        merchant_rules: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Allocates units to restock strictly within budget_lkr using semi-continuous MOQ constraints
    (x_i == 0 or eff_moq_i <= x_i <= max_units_i), standing merchant rules, and perishability caps.
    """
    if not deficits or budget_lkr <= 0:
        return {
            "items": [],
            "total_spent": 0.0,
            "total_spent_lkr": 0.0,
            "remaining_budget": budget_lkr,
            "remaining_budget_lkr": budget_lkr,
            "budget_limit_lkr": budget_lkr,
            "applied_rules": [],
        }

    prev_qty_map: Dict[str, int] = {}
    if previous_allocations:
        for pa in previous_allocations:
            prev_qty_map[str(pa.get("sku_id"))] = int(pa.get("units_ordered", 0))

    expiry_skip_skus = set()
    if expiry_alerts:
        for alert in expiry_alerts:
            if int(alert.get("days_to_expiry", 999)) <= 3:
                expiry_skip_skus.add(str(alert.get("sku_id")))

    rules_by_sku: Dict[str, Dict[str, Any]] = {}
    for rule in (merchant_rules or []):
        if rule.get("enabled", True) and rule.get("sku_id"):
            rules_by_sku[str(rule["sku_id"])] = rule

    candidates = []
    applied_rules: List[Dict[str, Any]] = []
    suppliers = _unique_suppliers(supplier_quotes)
    has_explicit_feedback = bool(
        merchant_feedback and merchant_feedback.strip().lower() not in ("", "invalid feedback")
    )

    for item in deficits:
        sku = str(item["sku_id"])
        # Perishability cap: do not stack fresh stock on items expiring in <=3d if safety stock is already met
        cur_stk = int(item.get("current_stock", 0))
        min_safe = int(item.get("min_safety_stock", 0))
        if sku in expiry_skip_skus and cur_stk >= min_safe and min_safe > 0:
            continue

        rule = rules_by_sku.get(sku)
        feedback_targeted = has_explicit_feedback and _feedback_targets_qty_override(
            str(item["product_name"]), sku, merchant_feedback, suppliers=suppliers
        )

        if rule and rule.get("blocked_sku"):
            if feedback_targeted:
                applied_rules.append({
                    "sku_id": sku,
                    "action": "feedback_override",
                    "detail": "Explicit feedback overrode standing blocked_sku rule",
                })
            else:
                applied_rules.append({
                    "sku_id": sku,
                    "action": "blocked_sku",
                    "detail": "Skipped SKU due to standing blocked_sku rule",
                })
                continue

        quotes = [q for q in supplier_quotes if str(q["sku_id"]) == sku and q.get("in_stock", True)]
        if not quotes:
            continue

        if rule and rule.get("blocked_supplier_id"):
            blocked_sup = str(rule["blocked_supplier_id"])
            filtered_quotes = [q for q in quotes if str(q.get("supplier_id")) != blocked_sup]
            if not filtered_quotes:
                applied_rules.append({
                    "sku_id": sku,
                    "action": "blocked_supplier_no_alternative",
                    "detail": f"All in-stock quotes excluded by blocked_supplier_id={blocked_sup}",
                })
                continue
            if len(filtered_quotes) < len(quotes):
                applied_rules.append({
                    "sku_id": sku,
                    "action": "blocked_supplier",
                    "detail": f"Excluded supplier {blocked_sup}",
                })
            quotes = filtered_quotes

        weight = 100.0 if item.get("abc_tier") == "A" else 50.0 if item.get("abc_tier") == "B" else 20.0
        if item.get("urgency") == "CRITICAL":
            weight *= 2.0
        raw_days = item.get("days_left")
        if isinstance(raw_days, (int, float)) and not isinstance(raw_days, bool) and math.isfinite(float(raw_days)) and float(raw_days) >= 0.0:
            weight *= 1.0 + max(0.0, (7.0 - min(7.0, float(raw_days))) / 5.0)

        max_u = int(item["units_needed"])
        cur_ordered = prev_qty_map.get(sku, 0)

        adj_weight, adj_min_units, adj_max_units = _apply_feedback_constraints(
            product_name=str(item["product_name"]),
            sku_id=sku,
            base_weight=weight,
            base_max_units=max_u,
            current_ordered_qty=cur_ordered,
            feedback=merchant_feedback,
            suppliers=suppliers,
        )

        if adj_max_units <= 0:
            continue

        if rule and rule.get("max_order_qty") is not None:
            cap_qty = int(rule["max_order_qty"])
            if feedback_targeted:
                applied_rules.append({
                    "sku_id": sku,
                    "action": "feedback_override",
                    "detail": f"Explicit feedback overrode standing max_order_qty={cap_qty}",
                })
            else:
                adj_max_units = min(adj_max_units, cap_qty)
                applied_rules.append({
                    "sku_id": sku,
                    "action": "max_order_qty",
                    "detail": f"Capped max units at {cap_qty}",
                })

        sorted_quotes = sorted(quotes, key=lambda x: x["unit_price_lkr"])
        allow_moq_override = bool(has_explicit_feedback and adj_weight != weight)
        feasible_quotes = (
            sorted_quotes
            if allow_moq_override
            else [q for q in sorted_quotes if max(1, int(q.get("moq", 1))) <= adj_max_units]
        )
        best_quote = feasible_quotes[0] if feasible_quotes else sorted_quotes[0]
        if rule and rule.get("preferred_supplier_id"):
            pref_sup = str(rule["preferred_supplier_id"])
            pref_matches = [q for q in sorted_quotes if str(q.get("supplier_id")) == pref_sup]
            if pref_matches:
                pref_quote = pref_matches[0]
                pref_moq = max(1, int(pref_quote.get("moq", 1)))
                if pref_moq <= adj_max_units or allow_moq_override:
                    best_quote = pref_quote
                    applied_rules.append({
                        "sku_id": sku,
                        "action": "preferred_supplier",
                        "detail": f"Selected preferred supplier {pref_sup}",
                    })
                else:
                    applied_rules.append({
                        "sku_id": sku,
                        "action": "preferred_supplier_fallback",
                        "detail": (
                            f"Preferred supplier {pref_sup} MOQ ({pref_moq}) exceeds "
                            f"max_units ({adj_max_units}); fell back to {best_quote['supplier_id']}"
                        ),
                    })
            else:
                applied_rules.append({
                    "sku_id": sku,
                    "action": "preferred_supplier_fallback",
                    "detail": (
                        f"Preferred supplier {pref_sup} unavailable or out of stock; "
                        f"fell back to {best_quote['supplier_id']}"
                    ),
                })

        moq_val = max(1, int(best_quote.get("moq", 1)))

        # Enforce MOQ unless explicit merchant feedback targeted a smaller quantity
        eff_moq = min(moq_val, adj_max_units) if allow_moq_override else moq_val
        if adj_max_units < eff_moq:
            continue

        cand_entry: Dict[str, Any] = {
            "sku_id": sku,
            "product_name": item["product_name"],
            "unit_price": float(best_quote["unit_price_lkr"]),
            "moq": moq_val,
            "eff_moq": eff_moq,
            "min_units": int(adj_min_units),
            "max_units": int(adj_max_units),
            "supplier_id": best_quote["supplier_id"],
            "supplier_name": best_quote["supplier_name"],
            "priority_weight": adj_weight
        }
        if item.get("confidence_score") is not None:
            cand_entry["confidence_score"] = int(item["confidence_score"])
        if item.get("confidence_level") is not None:
            cand_entry["confidence_level"] = str(item["confidence_level"])
        if item.get("projected_7d_range") is not None:
            cand_entry["projected_7d_range"] = dict(item["projected_7d_range"])
        candidates.append(cand_entry)

    if not candidates:
        return {
            "items": [],
            "total_spent": 0.0,
            "total_spent_lkr": 0.0,
            "remaining_budget": budget_lkr,
            "remaining_budget_lkr": budget_lkr,
            "budget_limit_lkr": budget_lkr,
            "applied_rules": applied_rules,
        }

    n = len(candidates)
    # Piecewise diminishing-returns MILP so cheap staples do not starve urgent high-cost SKUs.
    # Decision vector: [u_0..u_{n-1} (survival), v_0..v_{n-1} (top-up), y_0..y_{n-1} (binary indicator)]
    core_caps = [
        min(cand["max_units"], max(cand["eff_moq"], int(math.ceil(cand["max_units"] * 0.25))))
        for cand in candidates
    ]
    fill_caps = [
        max(0, cand["max_units"] - core_cap)
        for cand, core_cap in zip(candidates, core_caps)
    ]
    price_scales = [max(1.0, float(cand["unit_price"])) for cand in candidates]

    c_u = -np.array([cand["priority_weight"] * 10.0 * ps for cand, ps in zip(candidates, price_scales)], dtype=float)
    c_v = -np.array([cand["priority_weight"] * 1.0 * ps for cand, ps in zip(candidates, price_scales)], dtype=float)
    c_y = np.full(n, 0.01, dtype=float)
    c = np.concatenate([c_u, c_v, c_y])

    # Constraint rows:
    # Row 0: Sum(price_i * (u_i + v_i)) <= budget_lkr
    # Rows 1..n: u_i + v_i - eff_moq_i * y_i >= 0
    # Rows n+1..2n: u_i + v_i - max_units_i * y_i <= 0
    A_rows = []
    lb_rows = []
    ub_rows = []

    budget_row = np.zeros(3 * n, dtype=float)
    prices_arr = np.array([cand["unit_price"] for cand in candidates], dtype=float)
    budget_row[:n] = prices_arr
    budget_row[n:2 * n] = prices_arr
    A_rows.append(budget_row)
    lb_rows.append(0.0)
    ub_rows.append(float(budget_lkr))

    for i, cand in enumerate(candidates):
        moq_row = np.zeros(3 * n, dtype=float)
        moq_row[i] = 1.0
        moq_row[n + i] = 1.0
        moq_row[2 * n + i] = -float(cand["eff_moq"])
        A_rows.append(moq_row)
        lb_rows.append(0.0)
        ub_rows.append(np.inf)

        ub_link_row = np.zeros(3 * n, dtype=float)
        ub_link_row[i] = 1.0
        ub_link_row[n + i] = 1.0
        ub_link_row[2 * n + i] = -float(cand["max_units"])
        A_rows.append(ub_link_row)
        lb_rows.append(-np.inf)
        ub_rows.append(0.0)

    constraints = LinearConstraint(np.vstack(A_rows), lb_rows, ub_rows)
    lb = np.concatenate([
        np.array([min(cand["min_units"], core_cap) for cand, core_cap in zip(candidates, core_caps)], dtype=float),
        np.zeros(n, dtype=float),
        np.zeros(n, dtype=float),
    ])
    ub = np.concatenate([
        np.array(core_caps, dtype=float),
        np.array(fill_caps, dtype=float),
        np.ones(n, dtype=float),
    ])
    bounds = Bounds(lb=lb, ub=ub)
    integrality = np.ones(3 * n)

    res = milp(c=c, constraints=constraints, bounds=bounds, integrality=integrality)

    allocated_items = []
    total_spent = 0.0

    if res.success:
        allocations = np.round(res.x[:n] + res.x[n:2 * n]).astype(int)
        for cand, qty in zip(candidates, allocations):
            qty_int = int(qty)
            if qty_int > 0:
                cost = float(round(qty_int * cand["unit_price"], 2))
                total_spent += cost
                alloc_entry: Dict[str, Any] = {
                    "sku_id": str(cand["sku_id"]),
                    "product_name": str(cand["product_name"]),
                    "units_ordered": int(qty_int),
                    "unit_price_lkr": float(cand["unit_price"]),
                    "total_cost_lkr": float(cost),
                    "supplier_id": str(cand["supplier_id"]),
                    "supplier_name": str(cand["supplier_name"]),
                    "moq": int(cand["moq"])
                }
                for conf_key in ("confidence_score", "confidence_level"):
                    if conf_key in cand:
                        alloc_entry[conf_key] = cand[conf_key]
                if "projected_7d_range" in cand:
                    alloc_entry["projected_7d_range"] = dict(cand["projected_7d_range"])
                allocated_items.append(alloc_entry)

    return {
        "items": allocated_items,
        "total_spent_lkr": float(round(total_spent, 2)),
        "remaining_budget_lkr": float(round(budget_lkr - total_spent, 2)),
        "budget_limit_lkr": float(budget_lkr),
        "applied_rules": applied_rules,
    }
