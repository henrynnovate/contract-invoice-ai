
import pymupdf


def extract_pdf_text(file_bytes: bytes) -> str:
    """Extract text from a PDF document."""

    document = pymupdf.open(
        stream=file_bytes,
        filetype="pdf"
    )

    extracted_pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text")

        extracted_pages.append(
            f"--- Page {page_number} ---\n{text}"
        )

    document.close()

    return "\n\n".join(extracted_pages).strip()
