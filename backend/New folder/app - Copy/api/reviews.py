from uuid import UUID

from fastapi import APIRouter, HTTPException

from app.schemas.review import ReviewActionRequest, ReviewItem
from app.services.review_store import (
    get_review_item,
    list_review_items,
    record_decision,
)

router = APIRouter(prefix="/reviews", tags=["Reviews"])


@router.get("", response_model=list[ReviewItem])
def list_reviews():
    return list_review_items()


@router.get("/{review_id}", response_model=ReviewItem)
def get_review(review_id: UUID):
    item = get_review_item(review_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Review case not found.")
    return item


@router.post("/{review_id}/decision", response_model=ReviewItem)
def submit_decision(review_id: UUID, action: ReviewActionRequest):
    if not action.reviewer.strip():
        raise HTTPException(status_code=422, detail="Reviewer is required.")

    if not action.comment.strip():
        raise HTTPException(
            status_code=422,
            detail="A reason or comment is required.",
        )

    try:
        item = record_decision(review_id, action)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if item is None:
        raise HTTPException(status_code=404, detail="Review case not found.")

    return item