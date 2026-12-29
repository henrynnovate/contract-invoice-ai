
from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class ReviewStatus(str, Enum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    CLARIFICATION_REQUESTED = "clarification_requested"


class ReviewDecision(str, Enum):
    ACCEPT = "accept"
    REJECT = "reject"
    REQUEST_CLARIFICATION = "request_clarification"


class Discrepancy(BaseModel):
    field: str
    message: Optional[str] = None
    invoice_value: Optional[str] = None
    purchase_order_value: Optional[str] = None
    contract_value: Optional[str] = None
    source_type: str = "purchase_order"
    source_page: Optional[int] = None
    source_quote: Optional[str] = None
    difference: Optional[str] = None


class ReviewDecisionRecord(BaseModel):
    decision: ReviewDecision
    reviewer: str
    comment: str = ""
    decided_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ReviewItem(BaseModel):
    id: UUID = Field(default_factory=uuid4)

    invoice_filename: str
    purchase_order_filename: str
    contract_filename: Optional[str] = None

    invoice_number: Optional[str] = None
    purchase_order_number: Optional[str] = None
    vendor_name: Optional[str] = None

    item_description: Optional[str] = None
    invoice_row: Optional[int] = None
    purchase_order_row: Optional[int] = None
    contract_row: Optional[int] = None

    discrepancies: list[Discrepancy] = Field(
        default_factory=list
    )

    status: ReviewStatus = ReviewStatus.PENDING

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    decision_history: list[ReviewDecisionRecord] = Field(
        default_factory=list
    )


class ReviewActionRequest(BaseModel):
    decision: ReviewDecision
    reviewer: str = Field(min_length=1, max_length=120)
    comment: str = Field(default="", max_length=2000)

