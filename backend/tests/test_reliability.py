import asyncio
import hashlib
from io import BytesIO

import pytest
from fastapi import HTTPException, UploadFile

from app.api import documents
from app.schemas.document import Evidence, ExtractedDocument, ExtractedField
from app.services import ai_provider, contract_cache, duplicate_detector, review_store
from app.services.review_service import build_financial_review_items, build_review_items


def test_contract_cache_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(review_store, "DB_PATH", tmp_path / "reviews.sqlite3")
    extracted = ExtractedDocument(document_type="contract", extracted_fields=[
        ExtractedField(field_name="payment_terms", value="Net 45",
                       evidence=Evidence(page_number=1, quote="Payment Terms: Net 45"))
    ])
    analysis = {"extracted": extracted, "normalized": {"fields": []},
                "evidence": {"results": [{"field_name": "payment_terms", "status": "verified"}]}}
    assert contract_cache.load_contract_analysis("contract-hash") is None
    contract_cache.save_contract_analysis("contract-hash", analysis)
    cached = contract_cache.load_contract_analysis("contract-hash")
    assert cached["extracted"].extracted_fields[0].value == "Net 45"
    assert cached["evidence"] == analysis["evidence"]
    assert contract_cache.load_contract_analysis("different-hash") is None


def test_exact_three_document_reupload_skips_ai(tmp_path, monkeypatch):
    monkeypatch.setattr(duplicate_detector, "DB_PATH", tmp_path / "reviews.sqlite3")
    payloads = [b"%PDF-invoice", b"%PDF-po", b"%PDF-contract"]
    hashes = [hashlib.sha256(payload).hexdigest() for payload in payloads]
    duplicate_detector.record_completed_contract_reconciliation(*hashes)
    monkeypatch.setattr(documents, "extract_pdf_text", lambda *_: pytest.fail("AI path should be skipped"))
    files = [UploadFile(filename=name, file=BytesIO(data)) for name, data in zip(
        ["invoice.pdf", "po.pdf", "contract.pdf"], payloads)]
    with pytest.raises(HTTPException) as exc:
        asyncio.run(documents.reconcile_invoice_with_purchase_order(*files))
    assert exc.value.status_code == 409
    assert duplicate_detector.find_completed_contract_reconciliation(*hashes)
    assert not duplicate_detector.find_completed_contract_reconciliation(hashes[0], hashes[1], "other-contract")


def test_uncertain_po_and_required_arithmetic_create_review_cases():
    invoice = {"fields": [], "tables": []}
    po = {"fields": [], "tables": []}
    po_report = {"checks": [{"check": "line_items", "status": "needs_review", "details": [
        {"status": "needs_review", "description": "Pump", "invoice_row": 3,
         "message": "No matching PO item was found."}
    ]}]}
    items = build_review_items(po_report, invoice, po, "invoice.pdf", "po.pdf")
    assert len(items) == 1
    assert items[0].discrepancies[0].message == "No matching PO item was found."
    financial = {"checks": [
        {"check": "line_items_vs_subtotal", "status": "not_checked", "message": "Subtotal missing."},
        {"check": "tax_calculation", "status": "not_checked", "message": "No tax rate."},
    ]}
    items = build_financial_review_items(financial, invoice, "invoice.pdf", "po.pdf")
    assert len(items) == 1
    assert items[0].discrepancies[0].source_type == "invoice"


def test_masked_gemini_transport_error_can_fall_back():
    assert ai_provider._is_transient(AttributeError("module aiohttp has no attribute ClientConnectorDNSError"))
    assert not ai_provider._is_transient(AttributeError("unrelated application bug"))
