
from pydantic import BaseModel, Field
from typing import Optional


class Evidence(BaseModel):
    page_number: Optional[int] = None
    quote: Optional[str] = None


class InvoiceLineItem(BaseModel):
    description: str
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    line_total: Optional[float] = None


class InvoiceData(BaseModel):
    document_type: str = "invoice"

    vendor_name: Optional[str] = None
    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    due_date: Optional[str] = None

    currency: Optional[str] = None
    subtotal: Optional[float] = None
    tax_amount: Optional[float] = None
    total_amount: Optional[float] = None

    payment_terms: Optional[str] = None

    line_items: list[InvoiceLineItem] = Field(default_factory=list)

    vendor_evidence: Optional[Evidence] = None
    invoice_number_evidence: Optional[Evidence] = None
    total_amount_evidence: Optional[Evidence] = None
