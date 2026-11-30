"""SQLite storage for receipts."""
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

DB_PATH = os.getenv("RECEIPT_DB_PATH", str(Path(__file__).with_name("receipts.db")))

SCHEMA = """
CREATE TABLE IF NOT EXISTS receipts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    merchant TEXT, receipt_date TEXT, currency TEXT,
    subtotal REAL, tax REAL, discount REAL, total REAL,
    payment_method TEXT, language TEXT,
    raw_ocr TEXT, source_name TEXT, image_hash TEXT UNIQUE, created_at TEXT
);
CREATE TABLE IF NOT EXISTS receipt_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    receipt_id INTEGER NOT NULL REFERENCES receipts(id) ON DELETE CASCADE,
    name TEXT, quantity REAL, unit_price REAL, total REAL
);
"""


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def find_by_hash(image_hash: str) -> int | None:
    with closing(_connect()) as conn:
        row = conn.execute("SELECT id FROM receipts WHERE image_hash = ?", (image_hash,)).fetchone()
    return row[0] if row else None


def save(receipt: dict, raw_ocr: str, source_name: str, image_hash: str) -> int:
    with closing(_connect()) as conn, conn:
        cursor = conn.execute(
            "INSERT INTO receipts (merchant, receipt_date, currency, subtotal, tax, discount, total,"
            " payment_method, language, raw_ocr, source_name, image_hash, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                receipt["merchant"], receipt["date"], receipt["currency"], receipt["subtotal"],
                receipt["tax"], receipt["discount"], receipt["total"], receipt["payment_method"],
                receipt["language"], raw_ocr, source_name, image_hash,
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        conn.executemany(
            "INSERT INTO receipt_items (receipt_id, name, quantity, unit_price, total)"
            " VALUES (?,?,?,?,?)",
            [(cursor.lastrowid, i["name"], i["quantity"], i["unit_price"], i["total"])
             for i in receipt["items"]],
        )
        return cursor.lastrowid


def delete(receipt_id: int) -> None:
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM receipts WHERE id = ?", (receipt_id,))


def tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    with closing(_connect()) as conn:
        receipts = pd.read_sql_query(
            "SELECT id, merchant, receipt_date, currency, subtotal, tax, discount, total,"
            " payment_method, language, source_name, created_at FROM receipts ORDER BY id DESC", conn)
        items = pd.read_sql_query(
            "SELECT i.receipt_id, r.merchant, i.name, i.quantity, i.unit_price, i.total"
            " FROM receipt_items i JOIN receipts r ON r.id = i.receipt_id"
            " ORDER BY i.receipt_id DESC, i.id", conn)
    return receipts, items
