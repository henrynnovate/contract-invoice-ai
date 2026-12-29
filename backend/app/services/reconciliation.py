import re
from decimal import Decimal, InvalidOperation
from typing import Any

# Common column labels used in invoices and purchase orders.
COLUMN_ALIASES = {
    "description": {
        "description", "item description", "item", "product", "service",
        "goods description", "material description"
    },
    "quantity": {"qty", "quantity", "ordered quantity", "invoiced quantity"},
    "unit_price": {
        "unit price", "price per unit", "rate", "unit cost"
    },
    "line_amount": {
        "amount", "line amount", "line total", "extended amount",
        "total amount"
    },
}

def normalize_text(value: Any) -> str:
    """Normalize text for basic, deterministic comparisons."""
    if value is None:
        return ""

    value = str(value).casefold().strip()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^\w\s]", "", value)

    return value

def parse_amount(value: Any, currency: str | None = None) -> Decimal | None:
    """Parse financial values, handling a known NGN OCR substitution."""

    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, (int, float, Decimal)):
        try:
            return Decimal(str(value))
        except InvalidOperation:
            return None

    text = str(value).strip()

    if not text:
        return None

    is_negative = text.startswith("(") and text.endswith(")")
    text = text.strip("()")

    # Some OCR engines misread the NGN naira symbol as capital I.
    # Only correct this when the document currency is explicitly NGN.
    if currency and currency.upper() == "NGN":
        text = re.sub(r"^I(?=\d)", "", text)

    text = re.sub(
        r"(?i)\b(NGN|USD|GBP|EUR|NAIRA|DOLLARS)\b",
        "",
        text,
    )
    text = re.sub(r"[₦$€£,\s]", "", text)

    if not re.fullmatch(r"-?\d+(\.\d+)?", text):
        return None

    try:
        amount = Decimal(text)
        return -amount if is_negative else amount
    except InvalidOperation:
        return None
    
def get_field_value(document: dict, canonical_field: str):
    """Return a canonical field only when exactly one mapping exists."""
    matches = [
        field.get("value")
        for field in document.get("fields", [])
        if field.get("canonical_field") == canonical_field
    ]

    if len(matches) == 1:
        return matches[0]

    return None

def make_check(name: str, status: str, message: str, **details):
    return {
        "check": name,
        "status": status,
        "message": message,
        **details,
    }

def normalize_column_name(value: Any) -> str:
    """Normalize column headers, ignoring parenthetical unit/currency labels."""
    value = str(value).casefold().strip()
    value = re.sub(r"\([^)]*\)", "", value)
    value = re.sub(r"[^\w\s]", "", value)
    return re.sub(r"\s+", " ", value).strip()


def find_column_index(columns: list, aliases: set[str]) -> int | None:
    normalized_aliases = {
        normalize_column_name(alias) for alias in aliases
    }

    for index, column in enumerate(columns):
        if normalize_column_name(column) in normalized_aliases:
            return index

    return None

def get_line_items(document: dict) -> list[dict]:
    """Extract comparable line items from the first suitable table."""
    for table in document.get("tables", []):
        columns = table.get("columns", [])
        rows = table.get("rows", [])

        description_index = find_column_index(
            columns, COLUMN_ALIASES["description"]
        )
        quantity_index = find_column_index(
            columns, COLUMN_ALIASES["quantity"]
        )
        unit_price_index = find_column_index(
            columns, COLUMN_ALIASES["unit_price"]
        )
        amount_index = find_column_index(
            columns, COLUMN_ALIASES["line_amount"]
        )

        if description_index is None:
            continue

        items = []

        for row_number, row in enumerate(rows, start=1):
            if description_index >= len(row):
                continue

            description = str(row[description_index]).strip()

            if not description:
                continue

            items.append({
                "description": description,
                "normalized_description": normalize_text(description),
                "quantity": (
                    row[quantity_index]
                    if quantity_index is not None
                    and quantity_index < len(row)
                    else None
                ),
                "unit_price": (
                    row[unit_price_index]
                    if unit_price_index is not None
                    and unit_price_index < len(row)
                    else None
                ),
                "line_amount": (
                    row[amount_index]
                    if amount_index is not None
                    and amount_index < len(row)
                    else None
                ),
                "row_number": row_number,
            })

        if items:
            return items

    return []


def compare_line_items(invoice: dict, purchase_order: dict) -> dict:
    invoice_items = get_line_items(invoice)
    po_items = get_line_items(purchase_order)

    invoice_currency = get_field_value(invoice, "currency")
    po_currency = get_field_value(purchase_order, "currency")

    if (
        not invoice_items
        or not po_items
        or not invoice_currency
        or not po_currency
        or normalize_text(invoice_currency) != normalize_text(po_currency)
    ):
        return {
            "status": "needs_review",
            "message": "Comparable line items or matching currencies are unavailable.",
            "items": [],
        }

    tolerance = Decimal("0.01")
    used_po_rows = set()
    results = []

    def compare_values(invoice_item, po_item):
        comparisons = []

        for key in ("quantity", "unit_price", "line_amount"):
            invoice_value = parse_amount(
                invoice_item[key], invoice_currency
            )
            po_value = parse_amount(
                po_item[key], po_currency
            )

            if invoice_value is None or po_value is None:
                comparisons.append({
                    "field": key,
                    "status": "needs_review",
                    "invoice_value": invoice_item[key],
                    "purchase_order_value": po_item[key],
                    "message": "Could not safely parse both values.",
                })
                continue

            difference = abs(invoice_value - po_value)

            comparisons.append({
                "field": key,
                "status": (
                    "passed" if difference <= tolerance else "failed"
                ),
                "invoice_value": str(invoice_value),
                "purchase_order_value": str(po_value),
                "difference": str(difference),
            })

        return comparisons

    def comparison_score(comparisons):
        failed_count = sum(
            item["status"] == "failed" for item in comparisons
        )
        review_count = sum(
            item["status"] == "needs_review" for item in comparisons
        )

        total_difference = sum(
            (
                Decimal(item["difference"])
                for item in comparisons
                if "difference" in item
            ),
            Decimal("0"),
        )

        return failed_count, review_count, total_difference

    for invoice_item in invoice_items:
        candidates = [
            item for item in po_items
            if item["normalized_description"]
            == invoice_item["normalized_description"]
            and item["row_number"] not in used_po_rows
        ]

        if not candidates:
            results.append({
                "description": invoice_item["description"],
                "invoice_row": invoice_item["row_number"],
                "status": "needs_review",
                "message": "No unmatched PO item with this description was found.",
            })
            continue

        evaluated = []

        for candidate in candidates:
            comparisons = compare_values(invoice_item, candidate)
            score = comparison_score(comparisons)

            evaluated.append({
                "po_item": candidate,
                "comparisons": comparisons,
                "score": score,
            })

        evaluated.sort(key=lambda item: item["score"])
        best = evaluated[0]

        # If equally good candidates have different financial values,
        # the system cannot safely decide which PO row is the match.
        tied = [
            item for item in evaluated
            if item["score"] == best["score"]
        ]

        if len(tied) > 1:
            signatures = {
                tuple(
                    str(item["po_item"][key])
                    for key in ("quantity", "unit_price", "line_amount")
                )
                for item in tied
            }

            if len(signatures) > 1:
                results.append({
                    "description": invoice_item["description"],
                    "invoice_row": invoice_item["row_number"],
                    "status": "needs_review",
                    "message": (
                        "Multiple PO rows are equally plausible matches "
                        "but contain different values."
                    ),
                    "candidate_po_rows": [
                        item["po_item"]["row_number"]
                        for item in tied
                    ],
                })
                continue

        po_item = best["po_item"]
        used_po_rows.add(po_item["row_number"])

        comparison_statuses = [
            item["status"] for item in best["comparisons"]
        ]

        if "failed" in comparison_statuses:
            status = "failed"
        elif "needs_review" in comparison_statuses:
            status = "needs_review"
        else:
            status = "passed"

        results.append({
            "description": invoice_item["description"],
            "invoice_row": invoice_item["row_number"],
            "purchase_order_row": po_item["row_number"],
            "status": status,
            "comparisons": best["comparisons"],
        })

    # Every PO row must be accounted for.
    for item in po_items:
        if item["row_number"] not in used_po_rows:
            results.append({
                "description": item["description"],
                "purchase_order_row": item["row_number"],
                "status": "needs_review",
                "message": "PO item was not matched to an invoice row.",
            })

    statuses = [item["status"] for item in results]

    if "failed" in statuses:
        overall_status = "failed"
    elif "needs_review" in statuses:
        overall_status = "needs_review"
    else:
        overall_status = "passed"

    return {
        "status": overall_status,
        "items": results,
    }

def reconcile_documents(invoice: dict, purchase_order: dict) -> dict:
    """Reconcile an invoice against its corresponding purchase order."""

    checks = []

    # 1. Vendor name
    invoice_vendor = get_field_value(invoice, "vendor_name")
    po_vendor = get_field_value(purchase_order, "vendor_name")

    if invoice_vendor and po_vendor:
        vendor_match = (
            normalize_text(invoice_vendor) == normalize_text(po_vendor)
        )

        checks.append(make_check(
            "vendor_match",
            "passed" if vendor_match else "failed",
            "Vendor names match." if vendor_match else "Vendor names differ.",
            invoice_value=invoice_vendor,
            purchase_order_value=po_vendor,
        ))
    else:
        checks.append(make_check(
            "vendor_match",
            "needs_review",
            "Vendor name is missing or ambiguous in one or both documents.",
        ))

    # 2. Purchase order reference
    invoice_po_number = get_field_value(
        invoice, "purchase_order_number"
    )
    po_number = get_field_value(
        purchase_order, "purchase_order_number"
    )

    if invoice_po_number and po_number:
        reference_match = (
            normalize_text(invoice_po_number)
            == normalize_text(po_number)
        )

        checks.append(make_check(
            "purchase_order_reference",
            "passed" if reference_match else "failed",
            "PO references match." if reference_match else "Invoice references a different PO.",
            invoice_value=invoice_po_number,
            purchase_order_value=po_number,
        ))
    else:
        checks.append(make_check(
            "purchase_order_reference",
            "needs_review",
            "Could not verify the purchase order reference.",
            invoice_value=invoice_po_number,
            purchase_order_value=po_number,
        ))

    # 3. Currency
    invoice_currency = get_field_value(invoice, "currency")
    po_currency = get_field_value(purchase_order, "currency")

    if invoice_currency and po_currency:
        currency_match = (
            normalize_text(invoice_currency)
            == normalize_text(po_currency)
        )

        checks.append(make_check(
            "currency_match",
            "passed" if currency_match else "failed",
            "Currencies match." if currency_match else "Currencies differ.",
            invoice_value=invoice_currency,
            purchase_order_value=po_currency,
        ))
    else:
        checks.append(make_check(
            "currency_match",
            "needs_review",
            "Currency is missing or ambiguous.",
        ))

    # 4. Compare invoice subtotal against PO subtotal.
    invoice_subtotal = get_field_value(invoice, "subtotal")
    po_subtotal = get_field_value(purchase_order, "subtotal")

    if (
        invoice_currency
        and po_currency
        and normalize_text(invoice_currency) == normalize_text(po_currency)
        and invoice_subtotal is not None
        and po_subtotal is not None
    ):
        invoice_amount = parse_amount(
            invoice_subtotal, invoice_currency
        )
        po_amount = parse_amount(
            po_subtotal, po_currency
        )

        if invoice_amount is not None and po_amount is not None:
            difference = abs(invoice_amount - po_amount)
            matched = difference <= Decimal("0.01")

            checks.append(make_check(
                "subtotal_vs_po_subtotal",
                "passed" if matched else "failed",
                "Invoice and PO subtotals match."
                if matched else "Invoice and PO subtotals differ.",
                invoice_value=str(invoice_amount),
                purchase_order_value=str(po_amount),
                difference=str(difference),
            ))
        else:
            checks.append(make_check(
                "subtotal_vs_po_subtotal",
                "needs_review",
                "Could not safely parse both subtotal values.",
            ))
    else:
        checks.append(make_check(
            "subtotal_vs_po_subtotal",
            "needs_review",
            "Could not compare subtotals because values or matching currencies are missing.",
        ))

    # 5. Line-item comparison
    line_item_report = compare_line_items(invoice, purchase_order)

    checks.append(make_check(
        "line_items",
        line_item_report["status"],
        "Line-item comparison completed.",
        details=line_item_report["items"],
    ))

    statuses = [check["status"] for check in checks]

    if "failed" in statuses:
        overall_status = "failed"
    elif "needs_review" in statuses:
        overall_status = "needs_review"
    else:
        overall_status = "passed"

    return {
        "overall_status": overall_status,
        "summary": {
            "total_checks": len(checks),
            "passed": statuses.count("passed"),
            "failed": statuses.count("failed"),
            "needs_review": statuses.count("needs_review"),
        },
        "checks": checks,
    }
