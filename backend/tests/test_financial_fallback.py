import asyncio
import json

from app.services import ai_extractor
from app.services.financial_validator import validate_financials
from app.services.review_service import build_financial_review_items


def test_explicit_printed_totals_survive_model_omission(monkeypatch):
    async def model_without_totals(*args, **kwargs):
        return json.dumps({
            "document_type": "invoice", "extracted_fields": [],
            "tables": [{"table_name": "Items", "columns": ["Item", "Qty", "Unit Price", "Line Amount"],
                        "rows": [["Flange", "3", "92000", "276000"], ["Valve", "2", "50000", "100000"]],
                        "page_number": 1}], "sections": [],
        })

    monkeypatch.setattr(ai_extractor, "generate_json", model_without_totals)
    extracted = asyncio.run(ai_extractor.extract_document_data(
        "--- Page 1 ---\nSubtotal: NGN 386,000\nTax: NGN 0\nTotal: NGN 386,000"
    ))
    fields = {field.field_name: field for field in extracted.extracted_fields}
    assert fields["subtotal"].value == "NGN 386,000"
    assert fields["subtotal"].evidence.quote == "Subtotal: NGN 386,000"
    normalized = {"fields": [
        {"canonical_field": field.field_name, "value": field.value,
         "evidence": field.evidence.model_dump()}
        for field in extracted.extracted_fields
    ], "tables": [table.model_dump() for table in extracted.tables]}
    report = validate_financials(normalized)
    assert next(c for c in report["checks"] if c["check"] == "line_items_vs_subtotal")["status"] == "failed"
    reviews = build_financial_review_items(report, normalized, "invoice.pdf", "po.pdf")
    assert len(reviews) == 1
    assert reviews[0].discrepancies[0].source_type == "invoice"
