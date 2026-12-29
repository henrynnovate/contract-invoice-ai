
import re
from decimal import Decimal, InvalidOperation
from typing import Any

TOLERANCE = Decimal("0.01")


def parse_decimal(value: Any) -> Decimal | None:
    """Parse financial values without losing decimal precision."""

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

    # Support accounting notation, e.g. ($1,250.00)
    is_negative = text.startswith("(") and text.endswith(")")
    if is_negative:
        text = text[1:-1]

    # Remove currency symbols, codes, commas and whitespace.
    text = re.sub(r"[^\d.\-]", "", text)

    if not text or text in {"-", ".", "-."}:
        return None

    try:
        number = Decimal(text)
        return -abs(number) if is_negative else number
    except InvalidOperation:
        return None


def get_canonical_value(
    normalized_data: dict,
    canonical_name: str,
) -> tuple[Any, str | None]:
    """Retrieve one unambiguous canonical field."""

    matches = [
        field
        for field in normalized_data.get("fields", [])
        if field.get("canonical_field") == canonical_name
    ]

    if not matches:
        return None, f"{canonical_name} was not found."

    if len(matches) > 1:
        return None, f"Multiple fields map to {canonical_name}."

    return matches[0].get("value"), None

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

def make_check(
    name: str,
    status: str,
    message: str,
    expected: Decimal | None = None,
    actual: Decimal | None = None,
) -> dict:
    return {
        "check": name,
        "status": status,
        "message": message,
        "expected": str(expected) if expected is not None else None,
        "actual": str(actual) if actual is not None else None,
    }


def validate_financials(
    normalized_data: dict,
) -> dict[str, Any]:

    checks = []

    # 1. Validate quantity x unit price against each line amount.
    line_item_results = []
    checked_rows = 0
    skipped_rows = 0

    for table in normalized_data.get("tables", []):
        columns = table.get("columns", [])

        quantity_index = find_column_index(
            columns,
            {"qty", "quantity"}
        )

        unit_price_index = find_column_index(
            columns,
            {"unit price", "price per unit", "rate"}
        )

        amount_index = find_column_index(
            columns,
            {"amount", "line amount", "line total", "extended amount"}
        )

        if None in (quantity_index, unit_price_index, amount_index):
            continue

        for row_number, row in enumerate(table.get("rows", []), start=1):

            if max(quantity_index, unit_price_index, amount_index) >= len(row):
                skipped_rows += 1
                continue

            quantity = parse_decimal(row[quantity_index])
            unit_price = parse_decimal(row[unit_price_index])
            actual_amount = parse_decimal(row[amount_index])

            if None in (quantity, unit_price, actual_amount):
                skipped_rows += 1
                continue

            expected_amount = quantity * unit_price
            difference = abs(expected_amount - actual_amount)

            passed = difference <= TOLERANCE

            checked_rows += 1

            line_item_results.append({
                "table": table.get("table_name"),
                "row": row_number,
                "quantity": str(quantity),
                "unit_price": str(unit_price),
                "expected_amount": str(expected_amount),
                "actual_amount": str(actual_amount),
                "difference": str(difference),
                "status": "passed" if passed else "failed",
            })

    if checked_rows == 0:
        checks.append(make_check(
            "quantity_x_unit_price_vs_line_amount",
            "not_checked",
            "No line items had all three required numeric values."
        ))

    else:
        failed_rows = sum(
            item["status"] == "failed"
            for item in line_item_results
        )

        status = (
            "failed" if failed_rows
            else "not_checked" if skipped_rows
            else "passed"
        )

        message = (
            f"{failed_rows} of {checked_rows} checked line items "
            "have arithmetic discrepancies."
            if failed_rows
            else (
                f"All {checked_rows} checked line items agree, "
                f"but {skipped_rows} rows could not be checked."
                if skipped_rows
                else f"All {checked_rows} line items passed."
            )
        )

        check = make_check(
            "quantity_x_unit_price_vs_line_amount",
            status,
            message
        )

        check["checked_rows"] = checked_rows
        check["skipped_rows"] = skipped_rows
        check["line_item_results"] = line_item_results

        checks.append(check)

    # 1. Read the normalized financial fields.
    subtotal_raw, subtotal_error = get_canonical_value(
        normalized_data, "subtotal"
    )
    tax_raw, tax_error = get_canonical_value(
        normalized_data, "tax_amount"
    )
    total_raw, total_error = get_canonical_value(
        normalized_data, "total_amount"
    )

    subtotal = parse_decimal(subtotal_raw)
    tax = parse_decimal(tax_raw)
    total = parse_decimal(total_raw)

    # 2. Check whether line-item amounts add up to the subtotal.
    tables = normalized_data.get("tables", [])
    line_item_amounts = []

    for table in tables:
        amount_index = find_column_index(
            table.get("columns", []),
            {
                "amount",
                "line total",
                "line amount",
                "extended amount",
                "total amount",
            },
        )

        if amount_index is None:
            continue

        for row in table.get("rows", []):
            if amount_index >= len(row):
                continue

            amount = parse_decimal(row[amount_index])

            if amount is not None:
                line_item_amounts.append(amount)

    if subtotal is None:
        checks.append(make_check(
            "line_items_vs_subtotal",
            "not_checked",
            subtotal_error or "Subtotal could not be parsed."
        ))
    elif not line_item_amounts:
        checks.append(make_check(
            "line_items_vs_subtotal",
            "not_checked",
            "No parseable line-item amounts were found."
        ))
    else:
        calculated_subtotal = sum(
            line_item_amounts, Decimal("0")
        )
        difference = abs(calculated_subtotal - subtotal)

        checks.append(make_check(
            "line_items_vs_subtotal",
            "passed" if difference <= TOLERANCE else "failed",
            (
                "Line-item amounts agree with the subtotal."
                if difference <= TOLERANCE
                else "Line-item amounts do not agree with the subtotal."
            ),
            expected=subtotal,
            actual=calculated_subtotal,
        ))

    # 3. Check tax against the percentage in the line-item tax column.
    tax_rates = []

    for table in tables:
        columns = [
            str(column).strip().casefold()
            for column in table.get("columns", [])
        ]

        tax_index = next(
            (
                index
                for index, column in enumerate(columns)
                if column in {"tax", "tax rate", "vat rate"}
            ),
            None,
        )

        if tax_index is None:
            continue

        for row in table.get("rows", []):
            if tax_index >= len(row):
                continue

            raw_rate = str(row[tax_index]).strip()

            if raw_rate.endswith("%"):
                rate = parse_decimal(raw_rate[:-1])
                if rate is not None:
                    tax_rates.append(rate)

    unique_rates = set(tax_rates)

    if subtotal is None or tax is None:
        checks.append(make_check(
            "tax_calculation",
            "not_checked",
            tax_error or "Subtotal or tax amount is missing or invalid."
        ))
    elif len(unique_rates) == 1:
        rate = next(iter(unique_rates))
        calculated_tax = (
            subtotal * rate / Decimal("100")
        )
        difference = abs(calculated_tax - tax)

        checks.append(make_check(
            "tax_calculation",
            "passed" if difference <= TOLERANCE else "failed",
            (
                f"Tax agrees with the extracted rate of {rate}%."
                if difference <= TOLERANCE
                else f"Tax does not agree with the extracted rate of {rate}%."
            ),
            expected=calculated_tax,
            actual=tax,
        ))
    else:
        checks.append(make_check(
            "tax_calculation",
            "not_checked",
            "A single consistent percentage tax rate could not be established."
        ))

    # 4. Check subtotal + tax against total amount.
    if subtotal is None or tax is None or total is None:
        checks.append(make_check(
            "subtotal_plus_tax_vs_total",
            "not_checked",
            (
                total_error
                or subtotal_error
                or tax_error
                or "One or more financial values are missing or invalid."
            )
        ))
    else:
        calculated_total = subtotal + tax
        difference = abs(calculated_total - total)

        checks.append(make_check(
            "subtotal_plus_tax_vs_total",
            "passed" if difference <= TOLERANCE else "failed",
            (
                "Subtotal plus tax agrees with the total."
                if difference <= TOLERANCE
                else "Subtotal plus tax does not agree with the total."
            ),
            expected=calculated_total,
            actual=total,
        ))

    failed_count = sum(
        check["status"] == "failed" for check in checks
    )
    passed_count = sum(
        check["status"] == "passed" for check in checks
    )
    not_checked_count = sum(
        check["status"] == "not_checked" for check in checks
    )

    return {
        "overall_status": (
            "failed" if failed_count
            else "passed" if not_checked_count == 0
            else "incomplete"
        ),
        "summary": {
            "total_checks": len(checks),
            "passed": passed_count,
            "failed": failed_count,
            "not_checked": not_checked_count,
        },
        "checks": checks,
    }
