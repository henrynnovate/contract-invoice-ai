import asyncio

import pytest

from app.schemas.document import ExtractedDocument, ExtractedField
from app.services import ai_extractor, normalizer


def test_extraction_prompt_distinguishes_supplier_from_customer(
    monkeypatch,
) -> None:
    prompts = []

    async def fake_generate_json(prompt, **kwargs):
        prompts.append(prompt)
        return (
            '{"document_type":"Invoice","extracted_fields":[],'
            '"tables":[],"sections":[]}'
        )

    monkeypatch.setattr(ai_extractor, "generate_json", fake_generate_json)

    asyncio.run(ai_extractor.extract_document_data("invoice text"))

    assert "Do not mistake the customer for the supplier." in prompts[0]
    assert 'Bill To, Customer, Buyer, or Sold To' in prompts[0]
    assert '"vendor_name"' in prompts[0]
    assert '"customer_name"' in prompts[0]


def test_normalization_prompt_keeps_bill_to_as_customer(
    monkeypatch,
) -> None:
    prompts = []

    async def fake_generate_json(prompt, **kwargs):
        prompts.append(prompt)
        return '{"mappings":[]}'

    monkeypatch.setattr(normalizer, "generate_json", fake_generate_json)

    asyncio.run(normalizer.normalize_document(ExtractedDocument()))

    assert "never map a Bill To value to vendor_name" in prompts[0]
    assert "leave it unmapped rather than guessing" in prompts[0]


def test_normalization_prompt_maps_supported_po_reference_labels(
    monkeypatch,
) -> None:
    prompts = []

    async def fake_generate_json(prompt, **kwargs):
        prompts.append(prompt)
        return '{"mappings":[]}'

    monkeypatch.setattr(normalizer, "generate_json", fake_generate_json)

    asyncio.run(normalizer.normalize_document(ExtractedDocument()))

    assert '"PO Reference" maps to "purchase_order_number"' in prompts[0]
    assert '"PO Ref" maps to "purchase_order_number"' in prompts[0]
    assert '"Purchase Order Reference" maps to "purchase_order_number"' in prompts[0]
    assert '"PO Number" maps to "purchase_order_number"' in prompts[0]
    assert '"Purchase Order No." maps to "purchase_order_number"' in prompts[0]


@pytest.mark.parametrize(
    "label",
    [
        "PO Reference",
        "PO Ref",
        "Purchase Order Reference",
        "PO Number",
        "Purchase Order No.",
    ],
)
def test_supported_po_reference_labels_are_mapped_deterministically(
    monkeypatch,
    label: str,
) -> None:
    async def fake_generate_json(prompt, **kwargs):
        return '{"mappings":[]}'

    monkeypatch.setattr(normalizer, "generate_json", fake_generate_json)

    document = ExtractedDocument(
        extracted_fields=[
            ExtractedField(
                field_name="po_reference",
                original_label=label,
                value="PO-88421",
            )
        ]
    )

    result = asyncio.run(normalizer.normalize_document(document))

    assert result["fields"][0]["canonical_field"] == "purchase_order_number"
