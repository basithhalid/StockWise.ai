"""
src/forecasting/calibration.py
Pure-Python deterministic SKU demand calibration from merchant approval outcomes.
"""

import math
from typing import Any, Dict, List, Optional, Tuple


def _coerce_non_negative_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    """Parses a finite non-negative integer, returning default on bool, None, or non-finite inputs."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return default
        return max(0, int(value))
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(numeric):
        return default
    return max(0, int(numeric))


def _coerce_finite_float(value: Any, default: float = 1.0) -> float:
    """Parses a finite float, returning default on bool, None, or non-finite inputs."""
    if value is None or isinstance(value, bool):
        return default
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


def compute_sku_calibration_factors(
    outcomes: List[Dict[str, Any]],
    min_samples: int = 2,
    min_multiplier: float = 0.75,
    max_multiplier: float = 1.15,
) -> Dict[str, Dict[str, Any]]:
    """Computes bounded per-SKU multipliers from historical suggested vs. approved quantities."""
    grouped: Dict[str, List[Tuple[int, int]]] = {}
    for row in outcomes or []:
        if not isinstance(row, dict):
            continue
        sku_id = str(row.get("sku_id") or "").strip()
        if not sku_id:
            continue
        suggested = _coerce_non_negative_int(row.get("suggested_qty"))
        if suggested is None or suggested <= 0:
            continue
        approved = _coerce_non_negative_int(row.get("approved_qty"))
        if approved is None:
            continue
        grouped.setdefault(sku_id, []).append((suggested, approved))

    factors: Dict[str, Dict[str, Any]] = {}
    for sku_id, pairs in grouped.items():
        samples = len(pairs)
        if samples < min_samples:
            factors[sku_id] = {
                "sku_id": sku_id,
                "multiplier": 1.0,
                "samples": samples,
                "direction": "NEUTRAL",
                "reason": f"Only {samples} sample(s); need >= {min_samples} for calibration",
            }
            continue

        ratios = [approved / suggested for suggested, approved in pairs]
        down_count = sum(1 for r in ratios if r < 0.95)
        up_count = sum(1 for r in ratios if r > 1.05)
        total_suggested = sum(s for s, _ in pairs)
        total_approved = sum(a for _, a in pairs)
        avg_ratio = total_approved / total_suggested
        raw_mult = max(min_multiplier, min(max_multiplier, round(avg_ratio, 2)))

        consistent_decrease = raw_mult < 1.0 and down_count >= min_samples and down_count > up_count
        consistent_increase = raw_mult > 1.0 and up_count >= min_samples and up_count > down_count

        if abs(raw_mult - 1.0) >= 0.05 and (consistent_decrease or consistent_increase):
            multiplier = float(raw_mult)
            if multiplier < 1.0:
                direction = "DECREASE"
                reason = (
                    f"{down_count}/{samples} past approvals reduced qty "
                    f"(avg ratio {avg_ratio:.2f} -> {multiplier:.2f}x)"
                )
            else:
                direction = "INCREASE"
                reason = (
                    f"{up_count}/{samples} past approvals increased qty "
                    f"(avg ratio {avg_ratio:.2f} -> {multiplier:.2f}x)"
                )
        else:
            multiplier = 1.0
            direction = "NEUTRAL"
            reason = f"Mixed or minor deltas across {samples} approvals (avg ratio {avg_ratio:.2f})"

        factors[sku_id] = {
            "sku_id": sku_id,
            "multiplier": multiplier,
            "samples": samples,
            "direction": direction,
            "reason": reason,
        }

    return factors


def apply_calibration_to_deficits(
    deficits: List[Dict[str, Any]],
    factors_by_sku: Dict[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Returns shallow-copied calibrated deficits and metadata notes without mutating input."""
    calibrated_deficits: List[Dict[str, Any]] = []
    notes: List[Dict[str, Any]] = []

    for item in deficits or []:
        item_copy = {
            k: dict(v) if isinstance(v, dict) else (list(v) if isinstance(v, list) else v)
            for k, v in item.items()
        }
        sku_id = str(item_copy.get("sku_id") or "").strip()
        base_units = _coerce_non_negative_int(item_copy.get("units_needed"), default=0) or 0
        factor = (factors_by_sku or {}).get(sku_id)
        raw_multiplier = factor.get("multiplier") if factor and factor.get("multiplier") is not None else 1.0
        multiplier = _coerce_finite_float(raw_multiplier, default=1.0)

        if base_units > 0 and multiplier != 1.0:
            calibrated_units = max(1, int(round(base_units * multiplier)))
            item_copy["units_needed"] = calibrated_units
            product_name = str(item_copy.get("product_name") or sku_id)
            samples = _coerce_non_negative_int(factor.get("samples") if factor else 0, default=0) or 0
            direction = str(factor.get("direction") or ("DECREASE" if multiplier < 1.0 else "INCREASE"))
            notes.append(
                {
                    "sku_id": sku_id,
                    "product_name": product_name,
                    "base_units": base_units,
                    "calibrated_units": calibrated_units,
                    "multiplier": multiplier,
                    "samples": samples,
                    "direction": direction,
                    "message": (
                        f"{product_name} calibrated {multiplier:.2f}x from {samples} past approvals: "
                        f"{base_units} -> {calibrated_units} units"
                    ),
                }
            )

        calibrated_deficits.append(item_copy)

    return calibrated_deficits, notes
