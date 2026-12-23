import asyncio

import pytest
from fastapi import HTTPException

from app.api.usage import get_ai_usage


def test_ai_usage_report_requires_admin_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_USAGE_ADMIN_TOKEN", "test-token")

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(get_ai_usage(usage_token="wrong-token"))

    assert exc_info.value.status_code == 401


def test_ai_usage_report_returns_month_and_resets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setenv("AI_USAGE_ADMIN_TOKEN", "test-token")
    monkeypatch.setenv("AI_USAGE_DB_PATH", str(tmp_path / "usage.sqlite3"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_ACCOUNTS_JSON", raising=False)
    monkeypatch.delenv("GROQ_ACCOUNTS_JSON", raising=False)

    report = asyncio.run(
        get_ai_usage(month="2026-12", usage_token="test-token")
    )

    assert report["month"] == "2026-12"
    assert report["usage_window_resets_at"] == "2027-01-01T00:00:00+00:00"
    assert report["accounts"] == []


def test_ai_usage_report_rejects_invalid_month(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_USAGE_ADMIN_TOKEN", "test-token")

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            get_ai_usage(month="2026-13", usage_token="test-token")
        )

    assert exc_info.value.status_code == 400
