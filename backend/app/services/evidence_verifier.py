
import re
import unicodedata
from typing import Any

from app.schemas.document import ExtractedDocument


def split_pages(document_text: str) -> dict[int, str]:
    """
    Split extracted PDF text into individual pages.

    Expected format:
    --- Page 1 ---
    Page content
    --- Page 2 ---
    Page content
    """

    pattern = r"(?m)^--- Page (\d+) ---\s*$"
    matches = list(re.finditer(pattern, document_text))

    pages = {}

    for index, match in enumerate(matches):
        page_number = int(match.group(1))

        start = match.end()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(document_text)
        )

        pages[page_number] = document_text[start:end].strip()

    return pages


def normalize_text(text: str) -> str:
    """
    Normalize formatting differences without changing
    the underlying words.
    """

    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip().casefold()


def verify_evidence(
    extracted_document: ExtractedDocument,
    document_text: str,
) -> dict[str, Any]:
    """
    Verify whether each extracted field's evidence quote
    exists on its claimed source page.
    """

    pages = split_pages(document_text)

    results = []

    for field in extracted_document.extracted_fields:
        evidence = field.evidence

        if not evidence or not evidence.quote:
            results.append({
                "field_name": field.field_name,
                "status": "missing_evidence",
                "message": "No evidence quote was provided."
            })
            continue

        if evidence.page_number is None:
            results.append({
                "field_name": field.field_name,
                "status": "missing_page_number",
                "message": "Evidence has no page number."
            })
            continue

        page_text = pages.get(evidence.page_number)

        if page_text is None:
            results.append({
                "field_name": field.field_name,
                "status": "invalid_page",
                "message": "The referenced page does not exist."
            })
            continue

        quote = normalize_text(evidence.quote)
        source_page = normalize_text(page_text)

        if quote in source_page:
            status = "verified"
            message = "Evidence quote found on the referenced page."
        else:
            status = "unverified"
            message = "Evidence quote was not found on the referenced page."

        results.append({
            "field_name": field.field_name,
            "original_label": field.original_label,
            "value": field.value,
            "page_number": evidence.page_number,
            "quote": evidence.quote,
            "status": status,
            "message": message,
        })

    verified_count = sum(
        result["status"] == "verified"
        for result in results
    )

    return {
        "total_fields_checked": len(results),
        "verified_count": verified_count,
        "unverified_count": len(results) - verified_count,
        "all_evidence_verified": (
            len(results) > 0
            and verified_count == len(results)
        ),
        "results": results,
    }
