import hashlib
import re
import sqlite3
from typing import Any

from app.services.review_store import DB_PATH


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