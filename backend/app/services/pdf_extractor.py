
import pymupdf


def extract_pdf_text(file_bytes: bytes) -> str:
    """Extract text from a PDF document."""

    document = pymupdf.open(
        stream=file_bytes,
        filetype="pdf"
    )

    extracted_pages = []
    has_text = False

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text")
        has_text = has_text or bool(text.strip())

        extracted_pages.append(
            f"--- Page {page_number} ---\n{text}"
        )

    document.close()

    return "\n\n".join(extracted_pages).strip() if has_text else ""
