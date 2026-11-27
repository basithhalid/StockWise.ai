"""
tests/test_domain_foundation.py
Unit and integration tests for Milestone 1: SQLite additive schema, store_id isolation,
typed BusinessStatus envelopes, EntityResolutionService, Domain Services, and BusinessContextEngine.
"""

import sqlite3
from pathlib import Path

import pandas as pd

from src.backend import db as db_mod
from src.domain import (
    AnalyticsService,
    BusinessContextEngine,
    BusinessStatus,
    EntityResolutionService,
    InventoryService,
    ProcurementService,
    ProductService,
    SupplierService,
)


def _seed_sample_store(tmp_path: Path) -> str:
    db_path = str(tmp_path / "test_domain.db")
    root_dir = Path(__file__).resolve().parent.parent
    inv_df = pd.read_csv(root_dir / "data" / "sample_inventory.csv")
    sales_df = pd.read_csv(root_dir / "data" / "sample_sales.csv")
    db_mod.init_db(db_path)
    db_mod.seed_suppliers_from_json(str(root_dir / "data" / "sample_suppliers.json"), db_path=db_path)
    db_mod.sync_inventory_and_sales_from_records(
        inventory_records=inv_df.to_dict(orient="records"),
        sales_records=sales_df.to_dict(orient="records"),
        inventory_source="sample",
        sales_source="sample",
        db_path=db_path,
    )
    return db_path


def test_schema_migration_and_product_backfill(tmp_path: Path):
    db_path = _seed_sample_store(tmp_path)
    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert {"products", "product_aliases", "stock_movements", "audit_logs"}.issubset(tables)
        inv_cols = {row[1] for row in conn.execute("PRAGMA table_info(inventory_items)").fetchall()}
        assert "store_id" in inv_cols

    products = db_mod.list_products(db_path=db_path)
    assert len(products) == 12
    milk = next(p for p in products if p["sku_id"] == "SKU-001")
    assert milk["brand"] == "Anchor"
    assert milk["size_unit"] == "400g"


def test_entity_resolution_unseen_product_aliases_ambiguity_and_supplier(tmp_path: Path):
    db_path = _seed_sample_store(tmp_path)
    prod_svc = ProductService(db_path=db_path)

    # Register two previously unseen products of the same brand/category with different sizes
    r1 = prod_svc.register_product(
        sku_id="SKU-901",
        product_name="Lanka Fresh Yoghurt 100g",
        category="Dairy",
        brand="Lanka",
        size_unit="100g",
        aliases=["Lanka Cup Curd 100g"],
    )
    r2 = prod_svc.register_product(
        sku_id="SKU-902",
        product_name="Lanka Fresh Yoghurt 500g",
        category="Dairy",
        brand="Lanka",
        size_unit="500g",
    )
    assert r1.status == BusinessStatus.FOUND
    assert r2.status == BusinessStatus.FOUND

    # Duplicate prevention
    dup = prod_svc.register_product(sku_id="SKU-903", product_name="lanka fresh yoghurt 100g")
    assert dup.status == BusinessStatus.VALIDATION_ERROR

    resolver = EntityResolutionService(db_path=db_path)
    # Alias exact match
    alias_res = resolver.resolve_product("Lanka Cup Curd 100g")
    assert alias_res.status == BusinessStatus.FOUND
    assert alias_res.data["sku_id"] == "SKU-901"

    # Fuzzy match + size disambiguation
    fuzzy_res = resolver.resolve_product("lanka yoghrt 500g")
    assert fuzzy_res.status == BusinessStatus.FOUND
    assert fuzzy_res.data["sku_id"] == "SKU-902"

    # Ambiguous brand query without size
    amb_res = resolver.resolve_product("Lanka Fresh Yoghurt")
    assert amb_res.status == BusinessStatus.AMBIGUOUS
    assert len(amb_res.candidates) >= 2

    # Missing product
    miss_res = resolver.resolve_product("Nonexistent Quantum Soda 2L")
    assert miss_res.status == BusinessStatus.NOT_FOUND

    # Supplier resolution
    sup_res = resolver.resolve_supplier("pettah traders")
    assert sup_res.status == BusinessStatus.FOUND
    assert sup_res.data["supplier_id"] == "SUP-02"


def test_inventory_explicit_states_and_movement_ledger(tmp_path: Path):
    db_path = _seed_sample_store(tmp_path)
    inv_svc = InventoryService(db_path=db_path)
    prod_svc = ProductService(db_path=db_path)

    # Catalog product without inventory row -> NO_INVENTORY_RECORD (not zero!)
    prod_svc.register_product(sku_id="SKU-950", product_name="Ceylon Honey 250ml", category="Groceries")
    no_inv = inv_svc.get_stock("SKU-950")
    assert no_inv.status == BusinessStatus.NO_INVENTORY_RECORD

    # Store isolation: different store_id has no inventory record for SKU-001
    other_store_inv = InventoryService(store_id="store_b", db_path=db_path).get_stock("SKU-001")
    assert other_store_inv.status == BusinessStatus.NO_INVENTORY_RECORD

    # Zero stock vs negative validation
    z = inv_svc.update_stock("SKU-001", new_stock=0, notes="Sold out on shelf")
    assert z.status == BusinessStatus.ZERO_STOCK
    check_z = inv_svc.get_stock("SKU-001")
    assert check_z.status == BusinessStatus.ZERO_STOCK
    assert check_z.data["current_stock"] == 0

    bad = inv_svc.update_stock("SKU-001", qty_delta=-5)
    assert bad.status == BusinessStatus.VALIDATION_ERROR

    movements = inv_svc.get_stock_movements(sku_id="SKU-001")
    assert movements.status == BusinessStatus.FOUND
    assert movements.data[0]["after_stock"] == 0

    # Stale data check
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE inventory_items SET updated_at = '2020-01-01 00:00:00' WHERE sku_id = 'SKU-001'"
        )
        conn.commit()
    stale = inv_svc.get_stock("SKU-001", stale_after_hours=24.0)
    assert stale.status == BusinessStatus.STALE_DATA


def test_supplier_availability_procurement_analytics_and_context_engine(tmp_path: Path):
    db_path = _seed_sample_store(tmp_path)
    sup_svc = SupplierService(db_path=db_path)
    proc_svc = ProcurementService(db_path=db_path)
    analytics_svc = AnalyticsService(db_path=db_path)
    engine = BusinessContextEngine(db_path=db_path)

    # SKU-001 at SUP-01 is out of stock -> OUT_OF_STOCK; at SUP-999 -> NOT_FOUND; unlisted SKU -> NOT_LISTED
    oos = sup_svc.check_availability("SKU-001", supplier_query="Kumara")
    assert oos.status == BusinessStatus.OUT_OF_STOCK

    ProductService(db_path=db_path).register_product(sku_id="SKU-999", product_name="Local Ginger Beer 300ml")
    not_listed = sup_svc.check_availability("SKU-999")
    assert not_listed.status == BusinessStatus.NOT_LISTED

    # Context engine unified lookup
    ctx = engine.get_product_context("Anchor Milk Powder")
    assert ctx.status == BusinessStatus.FOUND
    assert ctx.data["product"]["sku_id"] == "SKU-001"
    assert len(ctx.data["supplier_quotes"]) == 2

    # ABC classification & procurement receive stock_movements
    abc = analytics_svc.get_abc_classification()
    assert abc.status == BusinessStatus.FOUND
    assert any(row["abc_class"] == "A" for row in abc.data)

    db_mod.save_purchase_order(
        {
            "po_id": "PO-TEST-M1",
            "created_at": "2026-11-27 10:00:00",
            "budget_limit_lkr": 15000.0,
            "total_spent_lkr": 4240.0,
            "status": "APPROVED",
            "rationale": "Test PO",
            "items": [{"sku_id": "SKU-001", "units_ordered": 4, "unit_price_lkr": 1060.0, "total_cost_lkr": 4240.0}],
        },
        db_path=db_path,
    )
    recv = proc_svc.receive_po("PO-TEST-M1", adjustments=[{"sku_id": "SKU-001", "sold_since_order": 1, "received_qty": 4}])
    assert recv.status == BusinessStatus.FOUND
    assert recv.data["updated_items"][0]["after_stock"] == 5

    mv = db_mod.list_stock_movements(sku_id="SKU-001", db_path=db_path)
    assert [m["movement_type"] for m in mv[:2]] == ["RECEIPT", "SALE"] or {"RECEIPT", "SALE"}.issubset(
        {m["movement_type"] for m in mv}
    )
    logs = db_mod.list_audit_logs(db_path=db_path)
    assert any(l["action"] == "RECEIVE_PURCHASE_ORDER" for l in logs)


def test_inventory_supplier_reconciliation_and_upload_endpoint(tmp_path: Path, monkeypatch):
    import json
    from fastapi.testclient import TestClient
    from src.ui.api import app

    db_path = str(tmp_path / "recon.db")
    monkeypatch.setenv("STOCKWISE_DB_PATH", db_path)
    db_mod.init_db(db_path)
    db_mod.sync_inventory_from_records(
        [
            {"sku_id": "SKU-101", "product_name": "Anchor Milk Powder 400g", "category": "Dairy", "current_stock": 5, "min_safety_stock": 10, "unit_cost_lkr": 1000.0, "selling_price_lkr": 1150.0, "expiry_date": "2027-01-01"},
            {"sku_id": "SKU-102", "product_name": "White Sugar 1kg", "category": "Staples", "current_stock": 5, "min_safety_stock": 10, "unit_cost_lkr": 250.0, "selling_price_lkr": 280.0, "expiry_date": "2027-01-01"},
        ],
        source="custom",
        db_path=db_path,
    )

    sup_payload = {
        "suppliers": [
            {
                "supplier_id": "SUP-10",
                "supplier_name": "Island Traders",
                "delivery_days": ["Monday"],
                "lead_time_days": 1,
                "items": {
                    "SKU-001": {"product_name": "Anchor Milk Powder 400g", "unit_price_lkr": 990.0, "moq": 4, "in_stock": True},
                    "SKU-202": {"product_name": "Extra Ginger Soda 500ml", "unit_price_lkr": 180.0, "moq": 6, "in_stock": True},
                },
            }
        ]
    }
    client = TestClient(app)
    res = client.post(
        "/api/suppliers/upload",
        files={"suppliers_json": ("suppliers.json", json.dumps(sup_payload).encode("utf-8"), "application/json")},
    )
    assert res.status_code == 200
    recon = res.json()["reconciliation"]
    assert recon["status"] == "MISMATCHES_FOUND"
    assert recon["counts"]["NO_SUPPLIER_FOUND"] == 2  # SKU-101 & SKU-102 have no matching SKU in suppliers
    assert recon["counts"]["NOT_IN_INVENTORY"] == 1   # SKU-202 not in inventory
    assert recon["counts"]["POSSIBLE_SKU_MISMATCH"] == 1  # SKU-001 Anchor Milk matches SKU-101 in inventory
