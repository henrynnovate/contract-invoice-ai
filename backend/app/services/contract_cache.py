"""Persist successful contract extraction so a reused PDF needs no AI call."""

import json
import sqlite3
from typing import Any

from app.schemas.document import ExtractedDocument
from app.services import review_store

CACHE_VERSION = 1


def _connect() -> sqlite3.Connection:
    path = review_store.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS contract_analyses (
            file_hash TEXT NOT NULL,
            version INTEGER NOT NULL,
            data TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (file_hash, version)
        )
    """)
    return connection


def load_contract_analysis(file_hash: str) -> dict[str, Any] | None:
    connection = _connect()
    try:
        row = connection.execute(
            "SELECT data FROM contract_analyses WHERE file_hash = ? AND version = ?",
            (file_hash, CACHE_VERSION),
        ).fetchone()
        if row is None:
            return None
        data = json.loads(row[0])
        return {
            "extracted": ExtractedDocument.model_validate(data["extracted"]),
            "normalized": data["normalized"],
            "evidence": data["evidence"],
        }
    finally:
        connection.close()


def save_contract_analysis(file_hash: str, analysis: dict[str, Any]) -> None:
    payload = json.dumps({
        "extracted": analysis["extracted"].model_dump(mode="json"),
        "normalized": analysis["normalized"],
        "evidence": analysis["evidence"],
    })
    connection = _connect()
    try:
        connection.execute(
            "INSERT OR REPLACE INTO contract_analyses (file_hash, version, data) VALUES (?, ?, ?)",
            (file_hash, CACHE_VERSION, payload),
        )
        connection.commit()
    finally:
        connection.close()
