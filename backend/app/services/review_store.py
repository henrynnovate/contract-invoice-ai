import os
import sqlite3
from pathlib import Path
from uuid import UUID

from app.schemas.review import (
    ReviewActionRequest,
    ReviewDecision,
    ReviewDecisionRecord,
    ReviewItem,
    ReviewStatus,
)

# Default: backend/reviews.sqlite3
DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "reviews.sqlite3"
DB_PATH = Path(os.getenv("REVIEW_DB_PATH", str(DEFAULT_DB_PATH)))


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10, isolation_level=None)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS review_items (
            id TEXT PRIMARY KEY,
            data TEXT NOT NULL
        )
    """)
    return connection


def save_review_items(items: list[ReviewItem]) -> list[ReviewItem]:
    if not items:
        return []

    connection = _connect()
    try:
        connection.execute("BEGIN IMMEDIATE")
        saved_items = []

        for item in items:
            connection.execute(
                """
                INSERT OR IGNORE INTO review_items (id, data)
                VALUES (?, ?)
                """,
                (str(item.id), item.model_dump_json()),
            )

            row = connection.execute(
                "SELECT data FROM review_items WHERE id = ?",
                (str(item.id),),
            ).fetchone()
            saved_items.append(ReviewItem.model_validate_json(row[0]))

        connection.execute("COMMIT")
        return saved_items
    except Exception:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()

def list_review_items() -> list[ReviewItem]:
    connection = _connect()
    try:
        rows = connection.execute(
            "SELECT data FROM review_items ORDER BY rowid DESC"
        ).fetchall()
        return [ReviewItem.model_validate_json(row[0]) for row in rows]
    finally:
        connection.close()


def get_review_item(item_id: UUID) -> ReviewItem | None:
    connection = _connect()
    try:
        row = connection.execute(
            "SELECT data FROM review_items WHERE id = ?",
            (str(item_id),),
        ).fetchone()
        return ReviewItem.model_validate_json(row[0]) if row else None
    finally:
        connection.close()


def record_decision(
    item_id: UUID,
    action: ReviewActionRequest,
) -> ReviewItem | None:
    connection = _connect()
    try:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT data FROM review_items WHERE id = ?",
            (str(item_id),),
        ).fetchone()

        if row is None:
            connection.execute("ROLLBACK")
            return None

        item = ReviewItem.model_validate_json(row[0])

        if item.status in {ReviewStatus.ACCEPTED, ReviewStatus.REJECTED}:
            connection.execute("ROLLBACK")
            raise ValueError("This review case already has a final decision.")

        item.decision_history.append(
            ReviewDecisionRecord(
                decision=action.decision,
                reviewer=action.reviewer.strip(),
                comment=action.comment.strip(),
            )
        )
        item.status = {
            ReviewDecision.ACCEPT: ReviewStatus.ACCEPTED,
            ReviewDecision.REJECT: ReviewStatus.REJECTED,
            ReviewDecision.REQUEST_CLARIFICATION: (
                ReviewStatus.CLARIFICATION_REQUESTED
            ),
        }[action.decision]

        connection.execute(
            "UPDATE review_items SET data = ? WHERE id = ?",
            (item.model_dump_json(), str(item_id)),
        )
        connection.execute("COMMIT")
        return item
    except Exception:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()