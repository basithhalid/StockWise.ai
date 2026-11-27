"""
src/domain/procurement_service.py
Purchase order generation, budget-aware MILP optimization, approval tracking, and atomic receiving with sales reconciliation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.backend import db as db_mod
from src.domain.types import BusinessResult, BusinessStatus
from src.forecasting.optimizer import optimize_purchasing_plan


class ProcurementService:
    """Store-scoped procurement domain service."""

    def __init__(self, store_id: str = db_mod.DEFAULT_STORE_ID, db_path: Optional[str] = None) -> None:
        self.store_id = store_id
        self.db_path = db_path

    def optimize_allocation(
        self,
        *,
        budget_lkr: float,
        deficits: List[Dict[str, Any]],
        supplier_quotes: List[Dict[str, Any]],
        merchant_feedback: Optional[str] = None,
        previous_allocations: Optional[List[Dict[str, Any]]] = None,
        expiry_alerts: Optional[List[Dict[str, Any]]] = None,
    ) -> BusinessResult:
        """Runs deterministic MILP knapsack optimization respecting MOQs and standing rules."""
        if budget_lkr <= 0:
            return BusinessResult(
                status=BusinessStatus.VALIDATION_ERROR,
                entity_type="procurement_plan",
                confidence=0.0,
                message="budget_lkr must be greater than 0.",
            )
        rules = db_mod.list_merchant_rules(enabled_only=True, db_path=self.db_path)
        plan = optimize_purchasing_plan(
            budget_lkr=budget_lkr,
            deficits=deficits,
            supplier_quotes=supplier_quotes,
            merchant_feedback=merchant_feedback,
            previous_allocations=previous_allocations,
            expiry_alerts=expiry_alerts,
            merchant_rules=rules,
        )
        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="procurement_plan",
            data=plan,
            source="analytics",
            confidence=1.0,
        )

    def track_approvals(self, po_id: Optional[str] = None, limit: int = 20) -> BusinessResult:
        """Lists purchase orders or fetches a specific PO by ID."""
        if po_id:
            po = db_mod.get_purchase_order(po_id, db_path=self.db_path)
            if po is None:
                return BusinessResult(
                    status=BusinessStatus.NOT_FOUND,
                    entity_type="purchase_order",
                    confidence=0.0,
                    message=f"Purchase order '{po_id}' not found.",
                )
            return BusinessResult(
                status=BusinessStatus.FOUND,
                entity_type="purchase_order",
                data=po,
                source="database",
                last_updated=po.get("received_at") or po.get("created_at"),
                confidence=1.0,
            )

        orders = db_mod.list_purchase_orders(limit=limit, db_path=self.db_path)
        return BusinessResult(
            status=BusinessStatus.FOUND if orders else BusinessStatus.NOT_FOUND,
            entity_type="purchase_order",
            data=orders,
            source="database",
            last_updated=orders[0].get("created_at") if orders else None,
            confidence=1.0,
        )

    def receive_po(
        self,
        po_id: str,
        adjustments: Optional[List[Dict[str, Any]]] = None,
    ) -> BusinessResult:
        """Atomically receives an APPROVED PO, reconciles interim sales, and writes stock_movements."""
        try:
            receipt = db_mod.receive_purchase_order(
                po_id=po_id,
                adjustments=adjustments,
                db_path=self.db_path,
            )
            return BusinessResult(
                status=BusinessStatus.FOUND,
                entity_type="purchase_order_receipt",
                data=receipt,
                source="database",
                last_updated=receipt.get("received_at"),
                confidence=1.0,
            )
        except KeyError:
            return BusinessResult(
                status=BusinessStatus.NOT_FOUND,
                entity_type="purchase_order_receipt",
                confidence=0.0,
                message=f"Purchase order '{po_id}' not found.",
            )
        except (db_mod.OrderConflictError, ValueError) as exc:
            return BusinessResult(
                status=BusinessStatus.VALIDATION_ERROR,
                entity_type="purchase_order_receipt",
                confidence=0.0,
                message=str(exc),
            )
