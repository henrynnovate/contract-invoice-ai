
import asyncio
import hashlib
import json
from uuid import NAMESPACE_URL, uuid5

from fastapi import APIRouter, UploadFile, File, HTTPException
from starlette.datastructures import UploadFile as StarletteUploadFile

from app.services.pdf_extractor import extract_pdf_text
from app.services.ai_extractor import extract_document_data
from app.services.evidence_verifier import verify_evidence
from app.services.evidence_verifier import split_pages
from app.services.normalizer import normalize_document
from app.services.financial_validator import validate_financials
from app.services.reconciliation import reconcile_documents
from app.services.review_service import build_review_items, build_contract_review_items, build_financial_review_items
from app.services.contract_comparison import compare_contract
from app.services.contract_cache import load_contract_analysis, save_contract_analysis
from app.services.review_store import save_review_items
from app.services.duplicate_detector import (
    check_duplicate_invoice,
    find_completed_reconciliation,
    find_completed_contract_reconciliation,
    record_completed_reconciliation,
    record_completed_contract_reconciliation,
)
from app.services.ai_provider import AIProviderUnavailableError

router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)

MAX_FILE_SIZE = 10 * 1024 * 1024
RECONCILIATION_TIMEOUT_SECONDS = 120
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
        raise HTTPException(
            status_code=503,
            detail="AI providers are temporarily unavailable. Please try again shortly.",
        ) from exc

    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Invoice analysis failed."
        )

async def _reconcile_documents(
    invoice_file: UploadFile,
    purchase_order_file: UploadFile,
    contract_file: UploadFile | None = None,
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
        document_text = extract_pdf_text(file_bytes)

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
        contract_filename = None
        contract_bytes = None
        contract_hash = None
        if contract_file is not None:
            contract_filename, contract_bytes = await read_uploaded_pdf(contract_file)
            contract_hash = hashlib.sha256(contract_bytes).hexdigest()

        previous_reconciliation = (
            find_completed_reconciliation(invoice_hash=invoice_hash, purchase_order_hash=po_hash)
            if contract_file is None else None
        )

        if previous_reconciliation:
            raise HTTPException(
                status_code=409,
                detail=(
                    "This invoice PDF was already processed. No new analysis "
                    "or review case was created."
                ),
            )
        if contract_hash and find_completed_contract_reconciliation(invoice_hash, po_hash, contract_hash):
            raise HTTPException(
                status_code=409,
                detail="This exact invoice, PO, and contract combination was already processed. No new analysis or review case was created.",
            )

        invoice = await analyze_uploaded_pdf(invoice_filename, invoice_bytes)
        purchase_order = await analyze_uploaded_pdf(
            purchase_order_filename,
            purchase_order_bytes,
        )
        contract = None
        contract_report = None
        if contract_hash is not None:
            cached_contract = load_contract_analysis(contract_hash)
            if cached_contract is None:
                contract = await analyze_uploaded_pdf(contract_filename, contract_bytes)
                save_contract_analysis(contract_hash, contract)
            else:
                contract = {"filename": contract_filename, "file_bytes": contract_bytes, **cached_contract}
            contract_text = extract_pdf_text(contract_bytes)
            verified_fields = {
                result["field_name"] for result in contract["evidence"]["results"]
                if result["status"] == "verified"
            }
            contract_report = compare_contract(
                invoice["normalized"], contract["normalized"],
                split_pages(contract_text), verified_fields,
            )

        duplicate_report = check_duplicate_invoice(
            normalized_invoice=invoice["normalized"],
            file_bytes=invoice["file_bytes"],
            filename=invoice["filename"],
        )

        reconciliation_report = reconcile_documents(
            invoice=invoice["normalized"],
            purchase_order=purchase_order["normalized"],
        )
        financial_report = validate_financials(invoice["normalized"])

        review_items = build_review_items(
            reconciliation_report=reconciliation_report,
            invoice=invoice["normalized"],
            purchase_order=purchase_order["normalized"],
            invoice_filename=invoice_filename,
            purchase_order_filename=purchase_order_filename,
        )
        review_items.extend(build_financial_review_items(
            financial_report, invoice["normalized"], invoice_filename,
            purchase_order_filename,
        ))
        if contract_report is not None:
            review_items.extend(build_contract_review_items(
                contract_report, invoice["normalized"], invoice_filename,
                purchase_order_filename, contract["filename"],
            ))

        for item in review_items:
            identity = json.dumps(
                {
                    "invoice_hash": invoice_hash,
                    "po_hash": po_hash,
                    "contract_hash": contract_hash,
                    "source_type": item.discrepancies[0].source_type if item.discrepancies else None,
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

        response = {
            "invoice": {
                "filename": invoice["filename"],
                "extracted_data": invoice["extracted"].model_dump(
                    mode="json"
                ),
                "normalized_data": invoice["normalized"],
                "evidence_report": invoice["evidence"],
                "financial_report": financial_report,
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
        if contract is not None:
            response["contract"] = {
                "filename": contract["filename"],
                "extracted_data": contract["extracted"].model_dump(mode="json"),
                "normalized_data": contract["normalized"],
                "evidence_report": contract["evidence"],
            }
            response["contract_report"] = contract_report

        if contract is None:
            record_completed_reconciliation(
                invoice_hash=invoice_hash,
                purchase_order_hash=po_hash,
                invoice_filename=invoice_filename,
                purchase_order_filename=purchase_order_filename,
            )
        else:
            record_completed_contract_reconciliation(invoice_hash, po_hash, contract_hash)

        return response

    except HTTPException:
        raise

    except AIProviderUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail="AI providers are temporarily unavailable. Please try again shortly.",
        ) from exc

    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Document reconciliation failed."
        )


@router.post("/reconcile")
async def reconcile_invoice_with_purchase_order(
    invoice_file: UploadFile = File(...),
    purchase_order_file: UploadFile = File(...),
    contract_file: UploadFile | None = File(None),
):
    # FastAPI supplies None for an omitted file; direct Python callers see the File default.
    if not isinstance(contract_file, StarletteUploadFile):
        contract_file = None
    try:
        return await asyncio.wait_for(
            _reconcile_documents(invoice_file, purchase_order_file, contract_file)
            if contract_file is not None else _reconcile_documents(invoice_file, purchase_order_file),
            timeout=RECONCILIATION_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail=(
                "Reconciliation exceeded the 2-minute time limit. "
                "No new review case was created."
            ),
        ) from exc
