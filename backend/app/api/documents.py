from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.pdf_extractor import extract_pdf_text

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("/extract")
async def extract_document(
    file: UploadFile = File(...)
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF documents are supported."
        )

    file_bytes = await file.read()

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded document is empty."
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
            detail="No readable text found. This PDF may require OCR."
        )

    return {
        "filename": file.filename,
        "character_count": len(extracted_text),
        "extracted_text": extracted_text
    }