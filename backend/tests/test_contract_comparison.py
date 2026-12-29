from app.services.contract_comparison import compare_contract
from app.services.review_service import build_contract_review_items


def field(name, value, quote=None):
    return {"canonical_field": name, "original_field_name": name, "value": value,
            "evidence": {"page_number": 1, "quote": quote} if quote else None}


def test_explicit_contract_terms_and_rates_create_sourced_exception():
    invoice = {"fields": [field("currency", "NGN"), field("payment_terms", "Net 30")],
               "tables": [{"columns": ["Description", "Qty", "Unit Price"],
                           "rows": [["Flange", "4", "92000"]]}]}
    contract = {"fields": [field("currency", "NGN", "Currency: NGN"),
                           field("payment_terms", "Net 45", "Payment: Net 45")],
                "tables": [{"columns": ["Description", "Rate"], "rows": [["Flange", "92000"]],
                            "page_number": 1}]}
    report = compare_contract(invoice, contract,
                              {1: "Currency: NGN Payment: Net 45 Flange 92000"},
                              {"currency", "payment_terms"})
    statuses = {check["check"]: check["status"] for check in report["checks"]}
    assert statuses == {"contract_currency": "passed", "contract_payment_terms": "failed",
                        "contract_unit_price": "passed"}
    items = build_contract_review_items(report, invoice, "invoice.pdf", "po.pdf", "contract.pdf")
    assert len(items) == 1
    assert items[0].discrepancies[0].contract_value == "Net 45"
    assert items[0].discrepancies[0].source_quote == "Payment: Net 45"


def test_unverified_or_ambiguous_terms_never_pass():
    invoice = {"fields": [field("currency", "NGN"), field("payment_terms", "Net 30")], "tables": []}
    contract = {"fields": [field("currency", "NGN"), field("payment_terms", "Net 30")], "tables": []}
    report = compare_contract(invoice, contract, {}, set())
    assert all(check["status"] == "needs_review" for check in report["checks"])
