
import logging
import os
import hashlib
import json
from uuid import NAMESPACE_URL, uuid5

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.services.pdf_extractor import extract_pdf_text
from app.services.ai_extractor import extract_document_data
from app.services.evidence_verifier import verify_evidence
from app.services.normalizer import normalize_document
from app.services.financial_validator import validate_financials
from app.services.reconciliation import reconcile_documents
from app.services.review_service import build_review_items
from app.services.review_store import save_review_items
from app.services.duplicate_detector import check_duplicate_invoice

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)

MAX_FILE_SIZE = 10 * 1024 * 1024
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
        extracted_text = extract_pdf_text(file_bytes)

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
        document_text = extract_pdf_text(file_bytes)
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

    except Exception:
        logger.exception("Invoice analysis failed")
        raise HTTPException(
            status_code=502,
            detail="Invoice analysis failed."
        )

@router.post("/reconcile")
async def reconcile_invoice_with_purchase_order(
    invoice_file: UploadFile = File(...),
    purchase_order_file: UploadFile = File(...),
):
    async def analyze_uploaded_pdf(file: UploadFile):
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

        document_text = extract_pdf_text(file_bytes)
        _log_pdf_header_preview(file.filename, document_text)

        if not document_text:
            raise HTTPException(
                status_code=422,
                detail=f"No readable text found in {file.filename}."
            )

        if len(document_text) > 40000:
            raise HTTPException(
                status_code=413,
                detail=f"{file.filename} exceeds the processing limit."
            )

        extracted = await extract_document_data(document_text)
        normalized = await normalize_document(extracted)
        evidence = verify_evidence(
            extracted_document=extracted,
            document_text=document_text,
        )


        return {
            "filename": file.filename,
            "file_bytes": file_bytes,
            "extracted": extracted,
            "normalized": normalized,
            "evidence": evidence,
        }

    try:
        invoice = await analyze_uploaded_pdf(invoice_file)
        purchase_order = await analyze_uploaded_pdf(purchase_order_file)

        duplicate_report = check_duplicate_invoice(
            normalized_invoice=invoice["normalized"],
            file_bytes=invoice["file_bytes"],
            filename=invoice["filename"],
        )

        reconciliation_report = reconcile_documents(
            invoice=invoice["normalized"],
            purchase_order=purchase_order["normalized"],
        )

        review_items = build_review_items(
            reconciliation_report=reconciliation_report,
            invoice=invoice["normalized"],
            purchase_order=purchase_order["normalized"],
            invoice_filename=invoice_file.filename,
            purchase_order_filename=purchase_order_file.filename,
        )

        invoice_hash = hashlib.sha256(invoice["file_bytes"]).hexdigest()
        po_hash = hashlib.sha256(purchase_order["file_bytes"]).hexdigest()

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

        review_items = save_review_items(review_items)

        return {
            "invoice": {
                "filename": invoice["filename"],
                "extracted_data": invoice["extracted"].model_dump(
                    mode="json"
                ),
                "normalized_data": invoice["normalized"],
                "evidence_report": invoice["evidence"],
                "financial_report": validate_financials(
                    invoice["normalized"]
                ),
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

    except HTTPException:
        raise

    except Exception:
        logger.exception("Document reconciliation failed")
        raise HTTPException(
            status_code=502,
            detail="Document reconciliation failed."
        )