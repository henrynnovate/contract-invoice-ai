import hashlib
import re
import sqlite3
from typing import Any

from app.services.review_store import DB_PATH


def find_completed_contract_reconciliation(
    invoice_hash: str, purchase_order_hash: str, contract_hash: str,
) -> bool:
    if not DB_PATH.exists():
        return False
    connection = sqlite3.connect(DB_PATH, timeout=10)
    try:
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'completed_contract_reconciliations'"
        ).fetchone()
        if not exists:
            return False
        return connection.execute(
            "SELECT 1 FROM completed_contract_reconciliations WHERE invoice_hash = ? AND purchase_order_hash = ? AND contract_hash = ?",
            (invoice_hash, purchase_order_hash, contract_hash),
        ).fetchone() is not None
    finally:
        connection.close()


def record_completed_contract_reconciliation(
    invoice_hash: str, purchase_order_hash: str, contract_hash: str,
) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS completed_contract_reconciliations (
                invoice_hash TEXT NOT NULL,
                purchase_order_hash TEXT NOT NULL,
                contract_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (invoice_hash, purchase_order_hash, contract_hash)
            )
        """)
        connection.execute(
            "INSERT OR IGNORE INTO completed_contract_reconciliations (invoice_hash, purchase_order_hash, contract_hash) VALUES (?, ?, ?)",
            (invoice_hash, purchase_order_hash, contract_hash),
        )
        connection.commit()
    finally:
        connection.close()


def find_completed_reconciliation(
    invoice_hash: str,
    purchase_order_hash: str,
) -> dict[str, Any] | None:
    if not DB_PATH.exists():
        return None

    connection = sqlite3.connect(DB_PATH, timeout=10)

    try:
        table_exists = connection.execute(
            """
            SELECT 1 FROM sqlite_master
            WHERE type = 'table' AND name = 'completed_reconciliations'
            """
        ).fetchone()
        if not table_exists:
            return None

        row = connection.execute(
            """
            SELECT invoice_filename, purchase_order_filename
            FROM completed_reconciliations
            WHERE invoice_hash = ? AND purchase_order_hash = ?
            """,
            (invoice_hash, purchase_order_hash),
        ).fetchone()
        if not row:
            return None

        return {
            "status": "same_reconciliation_reupload",
            "previous_invoice_filename": row[0],
            "previous_purchase_order_filename": row[1],
        }
    finally:
        connection.close()


def record_completed_reconciliation(
    invoice_hash: str,
    purchase_order_hash: str,
    invoice_filename: str,
    purchase_order_filename: str,
) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10, isolation_level=None)

    try:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS completed_reconciliations (
                invoice_hash TEXT NOT NULL,
                purchase_order_hash TEXT NOT NULL,
                invoice_filename TEXT NOT NULL,
                purchase_order_filename TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (invoice_hash, purchase_order_hash)
            )
            """
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO completed_reconciliations (
                invoice_hash,
                purchase_order_hash,
                invoice_filename,
                purchase_order_filename
            ) VALUES (?, ?, ?, ?)
            """,
            (
                invoice_hash,
                purchase_order_hash,
                invoice_filename,
                purchase_order_filename,
            ),
        )
        connection.execute("COMMIT")
    except Exception:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def _field(document: dict[str, Any], name: str) -> str | None:
    matches = [
        str(field["value"]).strip()
        for field in document.get("fields", [])
        if field.get("canonical_field") == name
        and field.get("value") is not None
        and str(field["value"]).strip()
    ]
    return matches[0] if len(matches) == 1 else None


def _key(value: str) -> str:
    return re.sub(r"\s+", " ", value).casefold().strip()


def check_duplicate_invoice(
    normalized_invoice: dict[str, Any],
    file_bytes: bytes,
    filename: str,
) -> dict[str, Any]:
    vendor = _field(normalized_invoice, "vendor_name")
    invoice_number = _field(normalized_invoice, "invoice_number")

    if not vendor or not invoice_number:
        return {
            "status": "needs_review",
            "message": "Vendor or invoice number is missing or ambiguous.",
        }

    digest = hashlib.sha256(file_bytes).hexdigest()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10, isolation_level=None)

    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS processed_invoices (
                file_hash TEXT PRIMARY KEY,
                vendor_key TEXT NOT NULL,
                invoice_key TEXT NOT NULL,
                filename TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_invoice_identity
            ON processed_invoices (vendor_key, invoice_key)
        """)

        connection.execute("BEGIN IMMEDIATE")

        same_file = connection.execute(
            "SELECT filename FROM processed_invoices WHERE file_hash = ?",
            (digest,),
        ).fetchone()

        if same_file:
            connection.execute("COMMIT")
            return {
                "status": "same_file_reupload",
                "message": "This exact PDF was processed previously.",
                "previous_filename": same_file[0],
            }

        previous = connection.execute(
            """
            SELECT filename FROM processed_invoices
            WHERE vendor_key = ? AND invoice_key = ?
            LIMIT 1
            """,
            (_key(vendor), _key(invoice_number)),
        ).fetchone()

        connection.execute(
            """
            INSERT INTO processed_invoices
                (file_hash, vendor_key, invoice_key, filename)
            VALUES (?, ?, ?, ?)
            """,
            (digest, _key(vendor), _key(invoice_number), filename),
        )
        connection.execute("COMMIT")

        if previous:
            return {
                "status": "possible_duplicate",
                "message": (
                    "A different PDF with this vendor and invoice number "
                    "was processed previously."
                ),
                "previous_filename": previous[0],
            }

        return {
            "status": "new",
            "message": "No earlier invoice with this identity was found.",
        }

    except Exception:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
