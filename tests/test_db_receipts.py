"""
tests/test_db_receipts.py
Unit tests for SQLite live inventory_items store and atomic PO receipt persistence.
"""

from pathlib import Path

import pytest

from src.backend import db as db_mod
from src.backend.db import (
    OrderConflictError,
    ensure_inventory_seeded,
    get_purchase_order,
    list_inventory_items,
    list_purchase_orders,
    receive_purchase_order,
    save_purchase_order,
    sync_inventory_from_records,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_ensure_inventory_seeded_is_idempotent_and_non_overwriting(tmp_path):
    db_file = str(tmp_path / "seed_test.db")
    csv_path = str(ROOT_DIR / "data" / "sample_inventory.csv")

    ensure_inventory_seeded(csv_path, db_path=db_file)
    items = list_inventory_items(db_path=db_file)
    assert len(items) == 12
    by_sku = {it["sku_id"]: it for it in items}
    assert by_sku["SKU-001"]["current_stock"] == 2
    assert by_sku["SKU-002"]["current_stock"] == 5

    # Modify stock in SQLite, then call ensure_inventory_seeded again
    modified = [
        dict(it, current_stock=99 if it["sku_id"] == "SKU-001" else it["current_stock"])
        for it in items
    ]
    count = sync_inventory_from_records(modified, db_path=db_file)
    assert count == 12

    ensure_inventory_seeded(csv_path, db_path=db_file)
    after_by_sku = {it["sku_id"]: it for it in list_inventory_items(db_path=db_file)}
    assert after_by_sku["SKU-001"]["current_stock"] == 99


def test_sync_inventory_from_records_replaces_rows_and_normalizes_nan_expiry(tmp_path):
    db_file = str(tmp_path / "sync_test.db")

    first_batch = [
        {
            "sku_id": "SKU-A",
            "product_name": "Item A",
            "category": "Staples",
            "current_stock": 10,
            "min_safety_stock": 5,
            "unit_cost_lkr": 100.0,
            "selling_price_lkr": 120.0,
            "expiry_date": "2027-01-01",
        },
        {
            "sku_id": "SKU-B",
            "product_name": "Item B",
            "category": "Dairy",
            "current_stock": 4,
            "min_safety_stock": 8,
            "unit_cost_lkr": 200.0,
            "selling_price_lkr": 250.0,
            "expiry_date": float("nan"),
        },
    ]
    assert sync_inventory_from_records(first_batch, db_path=db_file) == 2

    second_batch = [
        {
            "sku_id": "SKU-C",
            "product_name": "Item C",
            "category": None,
            "current_stock": 7,
            "min_safety_stock": 3,
            "unit_cost_lkr": 50,
            "selling_price_lkr": 75,
            "expiry_date": float("nan"),
        },
        {
            "sku_id": "SKU-D",
            "product_name": "Item D",
            "category": "Snacks",
            "current_stock": 12,
            "min_safety_stock": 4,
            "unit_cost_lkr": 80.5,
            "selling_price_lkr": 99.0,
            "expiry_date": "   ",
        },
    ]
    assert sync_inventory_from_records(second_batch, db_path=db_file) == 2

    items = list_inventory_items(db_path=db_file)
    assert [it["sku_id"] for it in items] == ["SKU-C", "SKU-D"]
    assert items[0]["expiry_date"] is None
    assert items[1]["expiry_date"] is None


def test_receive_purchase_order_adjustments_floor_missing_sku_and_conflict(tmp_path):
    db_file = str(tmp_path / "receipt_test.db")
    ensure_inventory_seeded(str(ROOT_DIR / "data" / "sample_inventory.csv"), db_path=db_file)

    po = {
        "po_id": "PO-20261127-001",
        "created_at": "2026-11-27 09:00:00",
        "budget_limit_lkr": 30000.0,
        "total_spent_lkr": 16760.0,
        "status": "APPROVED",
        "rationale": "Test approval",
        "items": [
            {"sku_id": "SKU-001", "product_name": "Anchor Milk", "units_ordered": 11},
            {"sku_id": "SKU-002", "product_name": "White Sugar", "units_ordered": 20},
            {"sku_id": "SKU-003", "product_name": "Mysore Dhal", "units_ordered": 5},
            {"sku_id": "SKU-UNKNOWN", "product_name": "Ghost Item", "units_ordered": 4},
        ],
    }
    save_purchase_order(po, db_path=db_file)

    fetched = get_purchase_order("PO-20261127-001", db_path=db_file)
    assert fetched is not None
    assert fetched["status"] == "APPROVED"
    assert fetched["received_at"] is None
    assert len(fetched["items"]) == 4

    # SKU-001: before=2, sold=2, received=11 -> max(0, 2 - 2 + 11) = 11
    # SKU-002: before=5, sold=8, received=15 -> max(0, 5 - 8 + 15) = 12
    # SKU-003: before=8, sold=20, received=0 -> max(0, 8 - 20 + 0) = 0 (floor guard)
    # SKU-UNKNOWN: missing from inventory_items -> recorded in skipped_skus
    res = receive_purchase_order(
        "PO-20261127-001",
        adjustments=[
            {"sku_id": "SKU-001", "sold_since_order": 2, "received_qty": 11},
            {"sku_id": "SKU-002", "sold_since_order": 8, "received_qty": 15},
            {"sku_id": "SKU-003", "sold_since_order": 20, "received_qty": 0},
        ],
        db_path=db_file,
    )
    assert res["po_id"] == "PO-20261127-001"
    assert res["status"] == "RECEIVED"
    assert res["received_at"]
    assert res["skipped_skus"] == ["SKU-UNKNOWN"]

    updated_map = {it["sku_id"]: it for it in res["updated_items"]}
    assert updated_map["SKU-001"]["before_stock"] == 2
    assert updated_map["SKU-001"]["after_stock"] == 11
    assert updated_map["SKU-002"]["before_stock"] == 5
    assert updated_map["SKU-002"]["after_stock"] == 12
    assert updated_map["SKU-003"]["before_stock"] == 8
    assert updated_map["SKU-003"]["after_stock"] == 0

    after_by_sku = {it["sku_id"]: it["current_stock"] for it in list_inventory_items(db_path=db_file)}
    assert after_by_sku["SKU-001"] == 11
    assert after_by_sku["SKU-002"] == 12
    assert after_by_sku["SKU-003"] == 0

    po_after = get_purchase_order("PO-20261127-001", db_path=db_file)
    assert po_after["status"] == "RECEIVED"
    assert po_after["received_at"] == res["received_at"]
    listed = list_purchase_orders(limit=5, db_path=db_file)
    assert listed[0]["received_at"] == res["received_at"]

    # Duplicate receipt must raise OrderConflictError and leave stock untouched
    with pytest.raises(OrderConflictError):
        receive_purchase_order("PO-20261127-001", db_path=db_file)
    assert {it["sku_id"]: it["current_stock"] for it in list_inventory_items(db_path=db_file)}["SKU-001"] == 11


def test_receive_purchase_order_default_adjustments_and_missing_po(tmp_path):
    db_file = str(tmp_path / "defaults_test.db")
    ensure_inventory_seeded(str(ROOT_DIR / "data" / "sample_inventory.csv"), db_path=db_file)

    po = {
        "po_id": "PO-20261127-002",
        "created_at": "2026-11-27 10:00:00",
        "budget_limit_lkr": 10000.0,
        "total_spent_lkr": 5000.0,
        "status": "APPROVED",
        "rationale": "Default receipt",
        "items": [{"sku_id": "SKU-001", "product_name": "Anchor Milk", "units_ordered": 10}],
    }
    save_purchase_order(po, db_path=db_file)

    res = receive_purchase_order("PO-20261127-002", db_path=db_file)
    assert res["updated_items"][0]["sold_since_order"] == 0
    assert res["updated_items"][0]["received_qty"] == 10
    assert res["updated_items"][0]["after_stock"] == 12

    with pytest.raises(KeyError):
        receive_purchase_order("PO-DOES-NOT-EXIST", db_path=db_file)
    assert get_purchase_order("PO-DOES-NOT-EXIST", db_path=db_file) is None


@pytest.mark.parametrize(
    "bad_adjustment",
    [
        {"sku_id": "SKU-001", "sold_since_order": True, "received_qty": 5},
        {"sku_id": "SKU-001", "sold_since_order": 0, "received_qty": False},
        {"sku_id": "SKU-001", "sold_since_order": -1, "received_qty": 5},
        {"sku_id": "SKU-001", "sold_since_order": 0, "received_qty": -1},
        {"sku_id": "SKU-001", "sold_since_order": None, "received_qty": 5},
        {"sku_id": "SKU-001", "sold_since_order": 0, "received_qty": None},
        {"sku_id": "SKU-001", "sold_since_order": 1.5, "received_qty": 5},
        {"sku_id": "SKU-001", "sold_since_order": float("nan"), "received_qty": 5},
    ],
)
def test_receive_purchase_order_rejects_invalid_adjustments(tmp_path, bad_adjustment):
    db_file = str(tmp_path / "invalid_adj.db")
    ensure_inventory_seeded(str(ROOT_DIR / "data" / "sample_inventory.csv"), db_path=db_file)

    po = {
        "po_id": "PO-20261127-003",
        "created_at": "2026-11-27 11:00:00",
        "budget_limit_lkr": 10000.0,
        "total_spent_lkr": 5000.0,
        "status": "APPROVED",
        "rationale": "Validation test",
        "items": [{"sku_id": "SKU-001", "product_name": "Anchor Milk", "units_ordered": 10}],
    }
    save_purchase_order(po, db_path=db_file)

    with pytest.raises(ValueError):
        receive_purchase_order("PO-20261127-003", adjustments=[bad_adjustment], db_path=db_file)

    # PO must remain APPROVED and stock unchanged
    assert get_purchase_order("PO-20261127-003", db_path=db_file)["status"] == "APPROVED"
    by_sku = {it["sku_id"]: it["current_stock"] for it in list_inventory_items(db_path=db_file)}
    assert by_sku["SKU-001"] == 2


def test_legacy_purchase_orders_migration_and_save_preserves_received_at(tmp_path):
    import json
    import sqlite3

    db_file = str(tmp_path / "legacy_migration.db")
    with sqlite3.connect(db_file) as conn:
        conn.execute(
            """
            CREATE TABLE purchase_orders (
                po_id TEXT PRIMARY KEY,
                created_at TEXT,
                budget_lkr REAL,
                total_spent_lkr REAL,
                status TEXT,
                rationale TEXT,
                items_json TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO purchase_orders (po_id, created_at, budget_lkr, total_spent_lkr, status, rationale, items_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "PO-LEGACY-001",
                "2026-11-26 08:00:00",
                5000.0,
                2000.0,
                "APPROVED",
                "Legacy PO",
                json.dumps([{"sku_id": "SKU-001", "product_name": "Anchor Milk", "units_ordered": 5}]),
            ),
        )
        conn.commit()

    ensure_inventory_seeded(str(ROOT_DIR / "data" / "sample_inventory.csv"), db_path=db_file)
    legacy = get_purchase_order("PO-LEGACY-001", db_path=db_file)
    assert legacy is not None
    assert legacy["received_at"] is None

    res = receive_purchase_order("PO-LEGACY-001", db_path=db_file)
    saved_received_at = res["received_at"]
    assert saved_received_at

    # Re-saving without received_at must preserve the existing received_at
    save_purchase_order(
        {
            "po_id": "PO-LEGACY-001",
            "created_at": "2026-11-26 08:00:00",
            "budget_limit_lkr": 5000.0,
            "total_spent_lkr": 2000.0,
            "status": "RECEIVED",
            "rationale": "Updated rationale",
            "items": [{"sku_id": "SKU-001", "product_name": "Anchor Milk", "units_ordered": 5}],
        },
        db_path=db_file,
    )
    reloaded = get_purchase_order("PO-LEGACY-001", db_path=db_file)
    assert reloaded["received_at"] == saved_received_at
    assert reloaded["rationale"] == "Updated rationale"


def test_receive_purchase_order_aggregates_duplicate_po_items_and_partial_adjustments(tmp_path):
    db_file = str(tmp_path / "dup_po_items.db")
    ensure_inventory_seeded(str(ROOT_DIR / "data" / "sample_inventory.csv"), db_path=db_file)

    po = {
        "po_id": "PO-DUP-ITEMS-001",
        "created_at": "2026-11-27 12:00:00",
        "budget_limit_lkr": 20000.0,
        "total_spent_lkr": 12000.0,
        "status": "APPROVED",
        "rationale": "Split supplier order",
        "items": [
            {"sku_id": "SKU-001", "product_name": "Anchor Milk", "units_ordered": 4},
            {"sku_id": "SKU-001", "product_name": "Anchor Milk", "units_ordered": 6},
            {"sku_id": "SKU-002", "product_name": "White Sugar", "units_ordered": 5},
            {"sku_id": "SKU-002", "product_name": "White Sugar", "units_ordered": 5},
            {"sku_id": "SKU-GHOST", "product_name": "Missing", "units_ordered": 2},
            {"sku_id": "SKU-GHOST", "product_name": "Missing", "units_ordered": 3},
        ],
    }
    save_purchase_order(po, db_path=db_file)

    # Partial adjustments:
    # SKU-001 omits received_qty -> defaults to aggregated units_ordered (4 + 6 = 10); before=2, sold=1 -> 11
    # SKU-002 omits sold_since_order -> defaults to 0; before=5, received=7 -> 12
    res = receive_purchase_order(
        "PO-DUP-ITEMS-001",
        adjustments=[
            {"sku_id": "SKU-001", "sold_since_order": 1},
            {"sku_id": "SKU-002", "received_qty": 7},
        ],
        db_path=db_file,
    )
    assert len(res["updated_items"]) == 2
    assert res["skipped_skus"] == ["SKU-GHOST"]

    updated_map = {it["sku_id"]: it for it in res["updated_items"]}
    assert updated_map["SKU-001"]["received_qty"] == 10
    assert updated_map["SKU-001"]["after_stock"] == 11
    assert updated_map["SKU-002"]["sold_since_order"] == 0
    assert updated_map["SKU-002"]["after_stock"] == 12


def test_receive_purchase_order_rejects_duplicate_adjustment_and_string_qty(tmp_path):
    db_file = str(tmp_path / "edge_validation.db")
    ensure_inventory_seeded(str(ROOT_DIR / "data" / "sample_inventory.csv"), db_path=db_file)

    po = {
        "po_id": "PO-EDGE-001",
        "created_at": "2026-11-27 12:30:00",
        "budget_limit_lkr": 10000.0,
        "total_spent_lkr": 4000.0,
        "status": "APPROVED",
        "rationale": "Edge validation",
        "items": [{"sku_id": "SKU-001", "product_name": "Anchor Milk", "units_ordered": 5}],
    }
    save_purchase_order(po, db_path=db_file)

    with pytest.raises(ValueError):
        receive_purchase_order(
            "PO-EDGE-001",
            adjustments=[
                {"sku_id": "SKU-001", "sold_since_order": 0, "received_qty": 5},
                {"sku_id": "SKU-001", "sold_since_order": 1, "received_qty": 4},
            ],
            db_path=db_file,
        )

    with pytest.raises(ValueError):
        receive_purchase_order(
            "PO-EDGE-001",
            adjustments=[{"sku_id": "SKU-001", "sold_since_order": "5", "received_qty": 5}],
            db_path=db_file,
        )

    assert get_purchase_order("PO-EDGE-001", db_path=db_file)["status"] == "APPROVED"


def test_sync_inventory_from_records_invalid_and_empty_inputs(tmp_path):
    db_file = str(tmp_path / "sync_edge.db")
    ensure_inventory_seeded(str(ROOT_DIR / "data" / "sample_inventory.csv"), db_path=db_file)

    bad_records = [
        {"sku_id": "", "product_name": "X", "current_stock": 1, "min_safety_stock": 1, "unit_cost_lkr": 10, "selling_price_lkr": 12},
        {"sku_id": "SKU-X", "product_name": "X", "current_stock": True, "min_safety_stock": 1, "unit_cost_lkr": 10, "selling_price_lkr": 12},
        {"sku_id": "SKU-X", "product_name": "X", "current_stock": -1, "min_safety_stock": 1, "unit_cost_lkr": 10, "selling_price_lkr": 12},
        {"sku_id": "SKU-X", "product_name": "X", "current_stock": 1, "min_safety_stock": 1, "unit_cost_lkr": float("nan"), "selling_price_lkr": 12},
    ]
    for bad in bad_records:
        with pytest.raises(ValueError):
            sync_inventory_from_records([bad], db_path=db_file)
        assert len(list_inventory_items(db_path=db_file)) == 12

    assert sync_inventory_from_records([], db_path=db_file) == 0
    assert list_inventory_items(db_path=db_file) == []


def test_sales_seeding_sync_aggregation_and_source_tracking(tmp_path):
    db_file = str(tmp_path / "sales_store.db")
    sample_sales = str(ROOT_DIR / "data" / "sample_sales.csv")

    db_mod.ensure_sales_seeded(sample_sales, db_path=db_file)
    initial = db_mod.list_sales_records(db_path=db_file)
    assert len(initial) > 0
    assert db_mod.get_sales_source(db_path=db_file) == "sample"
    assert [(r["date"], r["sku_id"]) for r in initial] == sorted(
        (r["date"], r["sku_id"]) for r in initial
    )

    # Second seed call is a no-op when non-empty
    db_mod.sync_sales_from_records(
        [
            {"date": "2026-11-26", "sku_id": "SKU-002", "units_sold": 3},
            {"date": "2026-11-26", "sku_id": "SKU-002", "units_sold": 4},
            {"date": "2026-11-25", "sku_id": "SKU-001", "units_sold": 2},
        ],
        db_path=db_file,
        source="custom",
    )
    assert db_mod.get_sales_source(db_path=db_file) == "custom"
    db_mod.ensure_sales_seeded(sample_sales, db_path=db_file)
    rows = db_mod.list_sales_records(db_path=db_file)
    assert rows == [
        {"date": "2026-11-25", "sku_id": "SKU-001", "units_sold": 2},
        {"date": "2026-11-26", "sku_id": "SKU-002", "units_sold": 7},
    ]

    with pytest.raises(ValueError):
        db_mod.sync_sales_from_records(
            [{"date": "", "sku_id": "SKU-001", "units_sold": 1}],
            db_path=db_file,
        )
    with pytest.raises(ValueError):
        db_mod.sync_sales_from_records(
            [{"date": "2026-11-26", "sku_id": "SKU-001", "units_sold": -1}],
            db_path=db_file,
        )


def test_receive_purchase_order_upserts_sales_records_and_rolls_back(tmp_path):
    import sqlite3

    db_file = str(tmp_path / "receipt_sales.db")
    db_mod.sync_inventory_from_records(
        [
            {
                "sku_id": "SKU-001",
                "product_name": "Milk",
                "category": "Dairy",
                "current_stock": 10,
                "min_safety_stock": 12,
                "unit_cost_lkr": 1000.0,
                "selling_price_lkr": 1150.0,
                "expiry_date": "2027-01-01",
            },
            {
                "sku_id": "SKU-002",
                "product_name": "Sugar",
                "category": "Staples",
                "current_stock": 10,
                "min_safety_stock": 20,
                "unit_cost_lkr": 250.0,
                "selling_price_lkr": 275.0,
                "expiry_date": "2027-05-01",
            },
        ],
        db_path=db_file,
        source="custom",
    )
    db_mod.sync_sales_from_records(
        [{"date": "2026-11-20", "sku_id": "SKU-001", "units_sold": 4}],
        db_path=db_file,
        source="custom",
    )

    po1 = {
        "po_id": "PO-SALE-1",
        "budget_limit_lkr": 30000.0,
        "total_spent_lkr": 5000.0,
        "status": "APPROVED",
        "rationale": "First PO",
        "items": [
            {"sku_id": "SKU-001", "product_name": "Milk", "units_ordered": 5},
            {"sku_id": "SKU-002", "product_name": "Sugar", "units_ordered": 8},
        ],
    }
    po2 = {
        "po_id": "PO-SALE-2",
        "budget_limit_lkr": 30000.0,
        "total_spent_lkr": 5000.0,
        "status": "APPROVED",
        "rationale": "Second PO same day",
        "items": [{"sku_id": "SKU-001", "product_name": "Milk", "units_ordered": 4}],
    }
    db_mod.save_purchase_order(po1, db_path=db_file)
    db_mod.save_purchase_order(po2, db_path=db_file)

    r1 = db_mod.receive_purchase_order(
        "PO-SALE-1",
        adjustments=[
            {"sku_id": "SKU-001", "sold_since_order": 3, "received_qty": 5},
            {"sku_id": "SKU-002", "sold_since_order": 0, "received_qty": 8},
        ],
        db_path=db_file,
    )
    assert r1["sales_rows_written"] == 1
    receipt_day = r1["received_at"][:10]
    rows_after_1 = db_mod.list_sales_records(db_path=db_file)
    assert rows_after_1 == [
        {"date": "2026-11-20", "sku_id": "SKU-001", "units_sold": 4},
        {"date": receipt_day, "sku_id": "SKU-001", "units_sold": 3},
    ]

    # Same-day second receipt increments units_sold cleanly
    r2 = db_mod.receive_purchase_order(
        "PO-SALE-2",
        adjustments=[{"sku_id": "SKU-001", "sold_since_order": 2, "received_qty": 4}],
        db_path=db_file,
    )
    assert r2["sales_rows_written"] == 1
    rows_after_2 = db_mod.list_sales_records(db_path=db_file)
    assert rows_after_2[-1] == {"date": receipt_day, "sku_id": "SKU-001", "units_sold": 5}

    # Verify rollback undoes status, inventory, AND sales_records if an error occurs mid-transaction
    po3 = {
        "po_id": "PO-SALE-3",
        "budget_limit_lkr": 30000.0,
        "total_spent_lkr": 1000.0,
        "status": "APPROVED",
        "rationale": "Rollback test",
        "items": [{"sku_id": "SKU-001", "product_name": "Milk", "units_ordered": 2}],
    }
    db_mod.save_purchase_order(po3, db_path=db_file)
    with sqlite3.connect(db_file) as conn:
        conn.execute(
            """
            CREATE TRIGGER abort_sales_insert
            BEFORE INSERT ON sales_records
            WHEN NEW.sku_id = 'SKU-001' AND NEW.units_sold = 9
            BEGIN
                SELECT RAISE(ABORT, 'simulated failure');
            END;
            """
        )
    before_inv = {r["sku_id"]: r["current_stock"] for r in db_mod.list_inventory_items(db_path=db_file)}
    with pytest.raises(sqlite3.DatabaseError):
        db_mod.receive_purchase_order(
            "PO-SALE-3",
            adjustments=[{"sku_id": "SKU-001", "sold_since_order": 9, "received_qty": 2}],
            db_path=db_file,
        )
    assert db_mod.get_purchase_order("PO-SALE-3", db_path=db_file)["status"] == "APPROVED"
    assert {r["sku_id"]: r["current_stock"] for r in db_mod.list_inventory_items(db_path=db_file)} == before_inv
    assert db_mod.list_sales_records(db_path=db_file) == rows_after_2
