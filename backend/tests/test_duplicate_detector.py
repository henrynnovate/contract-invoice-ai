import asyncio
import hashlib
from io import BytesIO

import pytest
from fastapi import HTTPException, UploadFile

from app.api import documents
from app.services import duplicate_detector
from app.services.ai_provider import AIProviderUnavailableError


def test_completed_reconciliation_lookup_uses_both_pdf_hashes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        duplicate_detector,
        "DB_PATH",
        tmp_path / "reviews.sqlite3",
    )

    assert duplicate_detector.find_completed_reconciliation(
        "invoice-hash",
        "po-hash",
    ) is None

    duplicate_detector.record_completed_reconciliation(
        invoice_hash="invoice-hash",
        purchase_order_hash="po-hash",
        invoice_filename="invoice.pdf",
        purchase_order_filename="po.pdf",
    )

    assert duplicate_detector.find_completed_reconciliation(
        "invoice-hash",
        "po-hash",
    ) == {
        "status": "same_reconciliation_reupload",
        "previous_invoice_filename": "invoice.pdf",
        "previous_purchase_order_filename": "po.pdf",
    }
    assert duplicate_detector.find_completed_reconciliation(
        "invoice-hash",
        "different-po-hash",
    ) is None


def test_exact_completed_pair_returns_409_before_analysis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invoice_bytes = b"%PDF-invoice"
    purchase_order_bytes = b"%PDF-purchase-order"
    lookups = []

    def find_pair(invoice_hash, purchase_order_hash):
        lookups.append((invoice_hash, purchase_order_hash))
        return {"status": "same_reconciliation_reupload"}

    monkeypatch.setattr(documents, "find_completed_reconciliation", find_pair)
    monkeypatch.setattr(
        documents,
        "extract_pdf_text",
        lambda *_: pytest.fail("Duplicate uploads must skip PDF analysis."),
    )
    monkeypatch.setattr(
        documents,
        "extract_document_data",
        lambda *_: pytest.fail("Duplicate uploads must skip AI analysis."),
    )
    monkeypatch.setattr(
        documents,
        "save_review_items",
        lambda *_: pytest.fail("Duplicate uploads must not create review cases."),
    )

    invoice = UploadFile(
        filename="invoice.pdf",
        file=BytesIO(invoice_bytes),
    )
    purchase_order = UploadFile(
        filename="purchase-order.pdf",
        file=BytesIO(purchase_order_bytes),
    )

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            documents.reconcile_invoice_with_purchase_order(
                invoice,
                purchase_order,
            )
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail == (
        "This invoice PDF was already processed. No new analysis "
        "or review case was created."
    )
    assert lookups == [
        (
            hashlib.sha256(invoice_bytes).hexdigest(),
            hashlib.sha256(purchase_order_bytes).hexdigest(),
        )
    ]


def test_failed_analysis_does_not_mark_pair_as_completed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        duplicate_detector,
        "DB_PATH",
        tmp_path / "reviews.sqlite3",
    )
    monkeypatch.setattr(
        documents,
        "extract_pdf_text",
        lambda _: "--- Page 1 ---\nInvoice text",
    )

    async def fail_extraction(_):
        raise RuntimeError("AI extraction failed")

    monkeypatch.setattr(documents, "extract_document_data", fail_extraction)

    invoice = UploadFile(
        filename="invoice.pdf",
        file=BytesIO(b"%PDF-invoice"),
    )
    purchase_order = UploadFile(
        filename="purchase-order.pdf",
        file=BytesIO(b"%PDF-purchase-order"),
    )

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            documents.reconcile_invoice_with_purchase_order(
                invoice,
                purchase_order,
            )
        )

    assert exc_info.value.status_code == 502
    assert duplicate_detector.find_completed_reconciliation(
        hashlib.sha256(b"%PDF-invoice").hexdigest(),
        hashlib.sha256(b"%PDF-purchase-order").hexdigest(),
    ) is None


def test_reconciliation_deadline_returns_504_and_logs_request_id(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def slow_analysis(*_):
        await asyncio.sleep(0.1)

    monkeypatch.setattr(documents, "_reconcile_documents", slow_analysis)
    monkeypatch.setattr(documents, "RECONCILIATION_TIMEOUT_SECONDS", 0.01)

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            documents.reconcile_invoice_with_purchase_order(
                UploadFile(filename="invoice.pdf", file=BytesIO(b"")),
                UploadFile(filename="po.pdf", file=BytesIO(b"")),
            )
        )

    assert exc_info.value.status_code == 504
    assert "request_id=" in caplog.text


def test_unavailable_ai_provider_returns_503_without_review_case(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        duplicate_detector,
        "DB_PATH",
        tmp_path / "reviews.sqlite3",
    )
    monkeypatch.setattr(
        documents,
        "extract_pdf_text",
        lambda _: "--- Page 1 ---\nInvoice text",
    )

    async def unavailable(_):
        raise AIProviderUnavailableError("Providers unavailable")

    monkeypatch.setattr(documents, "extract_document_data", unavailable)
    monkeypatch.setattr(
        documents,
        "save_review_items",
        lambda *_: pytest.fail("No incomplete analysis should create reviews."),
    )

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            documents.reconcile_invoice_with_purchase_order(
                UploadFile(
                    filename="invoice.pdf",
                    file=BytesIO(b"%PDF-invoice"),
                ),
                UploadFile(
                    filename="purchase-order.pdf",
                    file=BytesIO(b"%PDF-purchase-order"),
                ),
            )
        )

    assert exc_info.value.status_code == 503
    assert "temporarily unavailable" in exc_info.value.detail
