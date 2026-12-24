
import asyncio
import logging
import os
import hashlib
import json
import time
from uuid import NAMESPACE_URL, uuid4, uuid5

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.services.pdf_extractor import extract_pdf_text
from app.services.ai_extractor import extract_document_data
from app.services.evidence_verifier import verify_evidence
from app.services.normalizer import normalize_document
from app.services.financial_validator import validate_financials
from app.services.reconciliation import reconcile_documents
from app.services.review_service import build_review_items
from app.services.review_store import save_review_items
from app.services.duplicate_detector import (
    check_duplicate_invoice,
    find_completed_reconciliation,
    record_completed_reconciliation,
)
from app.services.ai_provider import (
    AIProviderUnavailableError,
    request_id_context,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)

MAX_FILE_SIZE = 10 * 1024 * 1024
RECONCILIATION_TIMEOUT_SECONDS = 120
PDF_HEADER_PREVIEW_LINES = 30


def _log_pdf_header_preview(filename: str, document_text: str) -> None:
    if os.getenv("DEBUG_PDF_HEADER", "").strip().lower() not in {
        "1",
        "true",
        "yes",
    }:
        return

    preview = "\n".join(document_text.splitlines()[:PDF_HEADER_PREVIEW_LINES])
    print(
        f"Extracted text preview for {filename} "
        f"(first {PDF_HEADER_PREVIEW_LINES} lines):\n{preview}",
        flush=True,
    )


def _extract_pdf_text_timed(file_bytes: bytes) -> str:
    started = time.perf_counter()
    try:
        return extract_pdf_text(file_bytes)
    finally:
        logger.info(
            "Processing stage finished request_id=%s "
            "stage=pdf_text_extraction duration_ms=%.1f",
            request_id_context.get(),
            (time.perf_counter() - started) * 1000,
        )


def _log_database_duration(operation: str, started: float) -> None:
    logger.info(
        "Database operation finished request_id=%s operation=%s "
        "duration_ms=%.1f",
        request_id_context.get(),
        operation,
        (time.perf_counter() - started) * 1000,
    )


@router.post("/extract")
async def extract_document(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF documents are supported."
        )

    file_bytes = await file.read(MAX_FILE_SIZE + 1)

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 10 MB limit."
        )

    if not file_bytes.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file."
        )

    try:
        extracted_text = _extract_pdf_text_timed(file_bytes)

    except Exception:
        raise HTTPException(
            status_code=422,
            detail="Unable to read this PDF document."
        )

    if not extracted_text:
        raise HTTPException(
            status_code=422,
            detail="No readable text found."
        )

    return {
        "filename": file.filename,
        "character_count": len(extracted_text),
        "extracted_text": extracted_text
    }


@router.post("/analyze-invoice")
async def analyze_invoice(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF documents are supported."
        )

    file_bytes = await file.read(MAX_FILE_SIZE + 1)

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 10 MB limit."
        )

    if not file_bytes.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file."
        )

    try:
        document_text = _extract_pdf_text_timed(file_bytes)
        _log_pdf_header_preview(file.filename, document_text)

        if not document_text:
            raise HTTPException(
                status_code=422,
                detail="No readable text found."
            )

        if len(document_text) > 40000:
            raise HTTPException(
                status_code=413,
                detail="Document text exceeds the processing limit."
            )

        extracted_data = await extract_document_data(document_text)
        normalized_data = await normalize_document(extracted_data)
        financial_report = validate_financials(normalized_data)

        evidence_report = verify_evidence(
            extracted_document=extracted_data,
            document_text=document_text,
        )
        
        return {
            "filename": file.filename,
            "extracted_data": extracted_data.model_dump(mode="json"),
            "evidence_report": evidence_report,
            "normalized_data": normalized_data,
            "financial_report": financial_report,
        }

    except HTTPException:
        raise

    except AIProviderUnavailableError as exc:
        logger.warning("AI providers unavailable during invoice analysis.")
        raise HTTPException(
            status_code=503,
            detail="AI providers are temporarily unavailable. Please try again shortly.",
        ) from exc

    except Exception:
        logger.exception("Invoice analysis failed")
        raise HTTPException(
            status_code=502,
            detail="Invoice analysis failed."
        )

async def _reconcile_documents(
    invoice_file: UploadFile,
    purchase_order_file: UploadFile,
):
    async def read_uploaded_pdf(file: UploadFile) -> tuple[str, bytes]:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail="Only PDF documents are supported."
            )

        file_bytes = await file.read(MAX_FILE_SIZE + 1)

        if len(file_bytes) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"{file.filename} exceeds the 10 MB limit."
            )

        if not file_bytes.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail=f"{file.filename} is not a valid PDF."
            )

        return file.filename, file_bytes

    async def analyze_uploaded_pdf(filename: str, file_bytes: bytes):
        document_text = _extract_pdf_text_timed(file_bytes)
        _log_pdf_header_preview(filename, document_text)

        if not document_text:
            raise HTTPException(
                status_code=422,
                detail=f"No readable text found in {filename}."
            )

        if len(document_text) > 40000:
            raise HTTPException(
                status_code=413,
                detail=f"{filename} exceeds the processing limit."
            )

        extracted = await extract_document_data(document_text)
        normalized = await normalize_document(extracted)
        evidence = verify_evidence(
            extracted_document=extracted,
            document_text=document_text,
        )

        return {
            "filename": filename,
            "file_bytes": file_bytes,
            "extracted": extracted,
            "normalized": normalized,
            "evidence": evidence,
        }

    try:
        invoice_filename, invoice_bytes = await read_uploaded_pdf(invoice_file)
        purchase_order_filename, purchase_order_bytes = await read_uploaded_pdf(
            purchase_order_file
        )

        invoice_hash = hashlib.sha256(invoice_bytes).hexdigest()
        po_hash = hashlib.sha256(purchase_order_bytes).hexdigest()

        started = time.perf_counter()
        try:
            previous_reconciliation = find_completed_reconciliation(
                invoice_hash=invoice_hash,
                purchase_order_hash=po_hash,
            )
        finally:
            _log_database_duration("completed_reconciliation_lookup", started)

        if previous_reconciliation:
            logger.info(
                "Completed invoice/PO reconciliation re-upload detected "
                "request_id=%s",
                request_id_context.get(),
            )
            raise HTTPException(
                status_code=409,
                detail=(
                    "This invoice PDF was already processed. No new analysis "
                    "or review case was created."
                ),
            )

        invoice = await analyze_uploaded_pdf(invoice_filename, invoice_bytes)
        purchase_order = await analyze_uploaded_pdf(
            purchase_order_filename,
            purchase_order_bytes,
        )

        started = time.perf_counter()
        try:
            duplicate_report = check_duplicate_invoice(
                normalized_invoice=invoice["normalized"],
                file_bytes=invoice["file_bytes"],
                filename=invoice["filename"],
            )
        finally:
            _log_database_duration("invoice_duplicate_detection", started)

        started = time.perf_counter()
        try:
            reconciliation_report = reconcile_documents(
                invoice=invoice["normalized"],
                purchase_order=purchase_order["normalized"],
            )
        finally:
            logger.info(
                "Processing stage finished request_id=%s "
                "stage=document_reconciliation duration_ms=%.1f",
                request_id_context.get(),
                (time.perf_counter() - started) * 1000,
            )

        review_items = build_review_items(
            reconciliation_report=reconciliation_report,
            invoice=invoice["normalized"],
            purchase_order=purchase_order["normalized"],
            invoice_filename=invoice_filename,
            purchase_order_filename=purchase_order_filename,
        )

        for item in review_items:
            identity = json.dumps(
                {
                    "invoice_hash": invoice_hash,
                    "po_hash": po_hash,
                    "invoice_row": item.invoice_row,
                    "purchase_order_row": item.purchase_order_row,
                    "item_description": item.item_description,
                    "fields": sorted(
                        discrepancy.field for discrepancy in item.discrepancies
                    ),
                },
                sort_keys=True,
            )
            item.id = uuid5(NAMESPACE_URL, identity)

        started = time.perf_counter()
        try:
            review_items = save_review_items(review_items)
        finally:
            _log_database_duration("review_items_write", started)

        response = {
            "invoice": {
                "filename": invoice["filename"],
                "extracted_data": invoice["extracted"].model_dump(
                    mode="json"
                ),
                "normalized_data": invoice["normalized"],
                "evidence_report": invoice["evidence"],
                "financial_report": validate_financials(invoice["normalized"]),
            },
            "purchase_order": {
                "filename": purchase_order["filename"],
                "extracted_data": purchase_order["extracted"].model_dump(
                    mode="json"
                ),
                "normalized_data": purchase_order["normalized"],
                "evidence_report": purchase_order["evidence"],
            },
            "reconciliation_report": reconciliation_report,
            "duplicate_report": duplicate_report,
            "review_items": [
                item.model_dump(mode="json")
                for item in review_items
            ],
        }

        started = time.perf_counter()
        try:
            record_completed_reconciliation(
                invoice_hash=invoice_hash,
                purchase_order_hash=po_hash,
                invoice_filename=invoice_filename,
                purchase_order_filename=purchase_order_filename,
            )
        finally:
            _log_database_duration("completed_reconciliation_write", started)

        return response

    except HTTPException:
        raise

    except AIProviderUnavailableError as exc:
        logger.warning(
            "AI providers unavailable during reconciliation request_id=%s",
            request_id_context.get(),
        )
        raise HTTPException(
            status_code=503,
            detail="AI providers are temporarily unavailable. Please try again shortly.",
        ) from exc

    except Exception:
        logger.exception(
            "Document reconciliation failed request_id=%s",
            request_id_context.get(),
        )
        raise HTTPException(
            status_code=502,
            detail="Document reconciliation failed."
        )


@router.post("/reconcile")
async def reconcile_invoice_with_purchase_order(
    invoice_file: UploadFile = File(...),
    purchase_order_file: UploadFile = File(...),
):
    request_id = uuid4().hex[:12]
    request_token = request_id_context.set(request_id)
    endpoint_started = time.perf_counter()

    try:
        return await asyncio.wait_for(
            _reconcile_documents(invoice_file, purchase_order_file),
            timeout=RECONCILIATION_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        logger.warning(
            "Reconciliation deadline exceeded request_id=%s timeout_seconds=%s",
            request_id,
            RECONCILIATION_TIMEOUT_SECONDS,
        )
        raise HTTPException(
            status_code=504,
            detail=(
                "Reconciliation exceeded the 2-minute time limit. "
                "No new review case was created."
            ),
        ) from exc
    finally:
        logger.info(
            "Processing stage finished request_id=%s "
            "stage=reconcile_endpoint_total duration_ms=%.1f",
            request_id,
            (time.perf_counter() - endpoint_started) * 1000,
        )
        request_id_context.reset(request_token)