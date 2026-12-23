
from typing import Any

from app.schemas.review import (
    Discrepancy,
    ReviewItem,
)


def get_field_value(
    normalized_data: dict[str, Any],
    canonical_name: str,
) -> str | None:
    """Retrieve a non-empty value using its canonical field name."""

    for field in normalized_data.get("fields", []):
        if field.get("canonical_field") == canonical_name:
            value = field.get("value")

            if value is not None and str(value).strip():
                return str(value)

    return None


def build_review_items(
    reconciliation_report: dict[str, Any],
    invoice: dict[str, Any],
    purchase_order: dict[str, Any],
    invoice_filename: str,
    purchase_order_filename: str,
) -> list[ReviewItem]:

    review_items: list[ReviewItem] = []

    invoice_number = get_field_value(invoice, "invoice_number")
    purchase_order_number = get_field_value(
        purchase_order, "purchase_order_number"
    )
    vendor_name = get_field_value(invoice, "vendor_name")

    checks = reconciliation_report.get("checks", [])

    for check in checks:

        if check.get("status") != "failed":
            continue

        check_name = check.get("check", "unknown_check")

        # Handle failed line-item comparisons.
        if check_name == "line_items":

            line_comparisons = check.get("details", [])

            for line in line_comparisons:

                if line.get("status") != "failed":
                    continue

                discrepancies = []

                for comparison in line.get("comparisons", []):

                    if comparison.get("status") != "failed":
                        continue

                    discrepancies.append(
                        Discrepancy(
                            field=comparison.get("field", "unknown_field"),
                            invoice_value=(
                                str(comparison["invoice_value"])
                                if comparison.get("invoice_value") is not None
                                else None
                            ),
                            purchase_order_value=(
                                str(comparison["purchase_order_value"])
                                if comparison.get("purchase_order_value") is not None
                                else None
                            ),
                            difference=(
                                str(comparison["difference"])
                                if comparison.get("difference") is not None
                                else None
                            ),
                        )
                    )

                if not discrepancies:
                    continue

                review_items.append(
                    ReviewItem(
                        invoice_filename=invoice_filename,
                        purchase_order_filename=purchase_order_filename,
                        invoice_number=invoice_number,
                        purchase_order_number=purchase_order_number,
                        vendor_name=vendor_name,
                        item_description=line.get("description"),
                        invoice_row=line.get("invoice_row"),
                        purchase_order_row=line.get("purchase_order_row"),
                        discrepancies=discrepancies,
                    )
                )

            continue

        # Handle other failed reconciliation checks.
        review_items.append(
            ReviewItem(
                invoice_filename=invoice_filename,
                purchase_order_filename=purchase_order_filename,
                invoice_number=invoice_number,
                purchase_order_number=purchase_order_number,
                vendor_name=vendor_name,
                discrepancies=[
                    Discrepancy(
                        field=check_name,
                        invoice_value=(
                            str(check["invoice_value"])
                            if check.get("invoice_value") is not None
                            else None
                        ),
                        purchase_order_value=(
                            str(check["purchase_order_value"])
                            if check.get("purchase_order_value") is not None
                            else None
                        ),
                    )
                ],
            )
        )

    return review_items
