"""Conservative, evidence-backed invoice versus contract checks."""

import re
from decimal import Decimal
from typing import Any

from app.services.reconciliation import (
    find_column_index,
    get_line_items,
    normalize_text,
    parse_amount,
)


RATE_COLUMNS = {"unit price", "price per unit", "rate", "unit rate", "unit cost"}
DESCRIPTION_COLUMNS = {"description", "item description", "product", "service", "goods description"}


def _field(document: dict[str, Any], name: str) -> dict[str, Any] | None:
    matches = [field for field in document.get("fields", [])
               if field.get("canonical_field") == name and str(field.get("value") or "").strip()]
    return matches[0] if len(matches) == 1 else None


def _source(field: dict[str, Any] | None, verified_fields: set[str]) -> dict[str, Any] | None:
    if not field or field.get("original_field_name") not in verified_fields:
        return None
    evidence = field.get("evidence") or {}
    return {"page_number": evidence.get("page_number"), "quote": evidence.get("quote")}


def _payment_days(value: Any) -> int | None:
    match = re.fullmatch(r"\s*(?:net\s*|within\s*)?(\d{1,3})\s*(?:days?)?\s*", str(value), re.I)
    return int(match.group(1)) if match else None


def _contract_rates(contract: dict[str, Any], pages: dict[int, str]) -> list[dict[str, Any]]:
    rates = []
    for table in contract.get("tables", []):
        columns = table.get("columns", [])
        description_index = find_column_index(columns, DESCRIPTION_COLUMNS)
        rate_index = find_column_index(columns, RATE_COLUMNS)
        page = table.get("page_number")
        if description_index is None or rate_index is None or page not in pages:
            continue
        page_lines = pages[page].splitlines()
        for row_number, row in enumerate(table.get("rows", []), start=1):
            if max(description_index, rate_index) >= len(row):
                continue
            description, rate = str(row[description_index]).strip(), str(row[rate_index]).strip()
            # A table row is usable only when its key cells can be found on its claimed page.
            supporting_lines = [line.strip() for line in page_lines
                                if normalize_text(description) in normalize_text(line)
                                and normalize_text(rate) in normalize_text(line)]
            if not description or not rate or len(supporting_lines) != 1:
                continue
            rates.append({"description": description, "rate": rate, "row": row_number,
                          "source": {"page_number": page, "quote": supporting_lines[0]}})
    return rates


def compare_contract(
    invoice: dict[str, Any],
    contract: dict[str, Any],
    contract_pages: dict[int, str],
    verified_fields: set[str],
) -> dict[str, Any]:
    """Compare only explicit, source-verifiable terms; never infer contract quantity."""
    checks: list[dict[str, Any]] = []
    invoice_currency = _field(invoice, "currency")
    contract_currency = _field(contract, "currency")
    currency_source = _source(contract_currency, verified_fields)
    currencies_match = bool(invoice_currency and contract_currency and currency_source and
                            normalize_text(invoice_currency["value"]) == normalize_text(contract_currency["value"]))
    if invoice_currency and contract_currency and currency_source:
        checks.append({"check": "contract_currency", "status": "passed" if currencies_match else "failed",
                       "message": "Invoice and contract currencies match." if currencies_match else "Invoice and contract currencies differ.",
                       "invoice_value": str(invoice_currency["value"]), "contract_value": str(contract_currency["value"]),
                       "contract_source": currency_source})
    else:
        checks.append({"check": "contract_currency", "status": "needs_review",
                       "message": "A verified contract currency or invoice currency is unavailable."})

    invoice_terms = _field(invoice, "payment_terms")
    contract_terms = _field(contract, "payment_terms")
    terms_source = _source(contract_terms, verified_fields)
    invoice_days = _payment_days(invoice_terms["value"]) if invoice_terms else None
    contract_days = _payment_days(contract_terms["value"]) if contract_terms else None
    if terms_source and invoice_days is not None and contract_days is not None:
        matched = invoice_days == contract_days
        checks.append({"check": "contract_payment_terms", "status": "passed" if matched else "failed",
                       "message": "Payment periods match." if matched else "Invoice payment period differs from the contract.",
                       "invoice_value": str(invoice_terms["value"]), "contract_value": str(contract_terms["value"]),
                       "contract_source": terms_source})
    else:
        checks.append({"check": "contract_payment_terms", "status": "needs_review",
                       "message": "Payment terms are missing, unverified, or cannot be compared safely.",
                       "invoice_value": str(invoice_terms["value"]) if invoice_terms else None,
                       "contract_value": str(contract_terms["value"]) if contract_terms else None})

    rates = _contract_rates(contract, contract_pages)
    invoice_items = get_line_items(invoice)
    if not invoice_items:
        checks.append({"check": "contract_unit_prices", "status": "needs_review",
                       "message": "Invoice line items are unavailable."})
    for item in invoice_items:
        matches = [rate for rate in rates if normalize_text(rate["description"]) == item["normalized_description"]]
        base = {"check": "contract_unit_price", "item_description": item["description"],
                "invoice_row": item["row_number"]}
        if not currencies_match or len(matches) != 1:
            checks.append({**base, "status": "needs_review",
                           "message": "Matching currency and one verified contract rate are required."})
            continue
        rate = matches[0]
        invoice_amount = parse_amount(item["unit_price"], str(invoice_currency["value"]))
        contract_amount = parse_amount(rate["rate"], str(contract_currency["value"]))
        if invoice_amount is None or contract_amount is None:
            checks.append({**base, "status": "needs_review", "message": "A unit price could not be parsed safely."})
            continue
        difference = abs(invoice_amount - contract_amount)
        matched = difference <= Decimal("0.01")
        checks.append({**base, "status": "passed" if matched else "failed",
                       "message": "Unit price matches contract rate." if matched else "Unit price differs from contract rate.",
                       "invoice_value": str(invoice_amount), "contract_value": str(contract_amount),
                       "difference": str(difference), "contract_row": rate["row"],
                       "contract_source": rate["source"]})
    statuses = [check["status"] for check in checks]
    return {"overall_status": "failed" if "failed" in statuses else "needs_review" if "needs_review" in statuses else "passed",
            "summary": {status: statuses.count(status) for status in ("passed", "failed", "needs_review")},
            "checks": checks}
