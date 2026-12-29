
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

        if check.get("status") not in {"failed", "needs_review"}:
            continue

        check_name = check.get("check", "unknown_check")

        # Handle failed line-item comparisons.
        if check_name == "line_items":

            line_comparisons = check.get("details", [])

            for line in line_comparisons:

                if line.get("status") not in {"failed", "needs_review"}:
                    continue

                discrepancies = []

                for comparison in line.get("comparisons", []):

                    if comparison.get("status") not in {"failed", "needs_review"}:
                        continue

                    discrepancies.append(
                        Discrepancy(
                            field=comparison.get("field", "unknown_field"),
                            message=comparison.get("message"),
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
                    discrepancies.append(Discrepancy(
                        field="line_items", message=line.get("message") or check.get("message"),
                    ))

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
                        message=check.get("message"),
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


def build_contract_review_items(
    contract_report: dict[str, Any],
    invoice: dict[str, Any],
    invoice_filename: str,
    purchase_order_filename: str,
    contract_filename: str,
) -> list[ReviewItem]:
    """Keep contract findings distinct from purchase-order discrepancies."""
    items = []
    for check in contract_report.get("checks", []):
        if check.get("status") not in {"failed", "needs_review"}:
            continue
        source = check.get("contract_source") or {}
        items.append(ReviewItem(
            invoice_filename=invoice_filename,
            purchase_order_filename=purchase_order_filename,
            contract_filename=contract_filename,
            invoice_number=get_field_value(invoice, "invoice_number"),
            vendor_name=get_field_value(invoice, "vendor_name"),
            item_description=check.get("item_description"),
            invoice_row=check.get("invoice_row"),
            contract_row=check.get("contract_row"),
            discrepancies=[Discrepancy(
                field=check["check"],
                message=check.get("message"),
                invoice_value=check.get("invoice_value"),
                contract_value=check.get("contract_value"),
                difference=check.get("difference"),
                source_type="contract",
                source_page=source.get("page_number"),
                source_quote=source.get("quote"),
            )],
        ))
    return items


def build_financial_review_items(
    financial_report: dict[str, Any],
    invoice: dict[str, Any],
    invoice_filename: str,
    purchase_order_filename: str,
) -> list[ReviewItem]:
    """Route confirmed invoice arithmetic failures to the review queue."""
    items = []
    for check in financial_report.get("checks", []):
        if check.get("status") != "failed" and not (
            check.get("status") == "not_checked"
            and check.get("check") in {
                "quantity_x_unit_price_vs_line_amount",
                "line_items_vs_subtotal",
                "subtotal_plus_tax_vs_total",
            }
        ):
            continue
        field_name = "subtotal" if check.get("check") == "line_items_vs_subtotal" else None
        source_field = next((field for field in invoice.get("fields", [])
                             if field.get("canonical_field") == field_name), None)
        evidence = (source_field or {}).get("evidence") or {}
        items.append(ReviewItem(
            invoice_filename=invoice_filename,
            purchase_order_filename=purchase_order_filename,
            invoice_number=get_field_value(invoice, "invoice_number"),
            vendor_name=get_field_value(invoice, "vendor_name"),
            discrepancies=[Discrepancy(
                field=check.get("check", "financial_check"),
                message=check.get("message"),
                invoice_value=check.get("expected"),
                difference=f"Calculated: {check['actual']}" if check.get("actual") is not None else None,
                source_type="invoice",
                source_page=evidence.get("page_number"),
                source_quote=evidence.get("quote"),
            )],
        ))
    return items
