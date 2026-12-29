import asyncio
import json
import math
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()


def _database_path() -> Path:
    configured_path = os.getenv("AI_USAGE_DB_PATH")
    if configured_path:
        return Path(configured_path)
    return Path(__file__).resolve().parents[2] / "data" / "ai_usage.sqlite3"


def _connect() -> sqlite3.Connection:
    path = _database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS ai_usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            provider TEXT NOT NULL,
            account_alias TEXT NOT NULL,
            model TEXT NOT NULL,
            operation TEXT NOT NULL,
            status TEXT NOT NULL,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            estimated_cost_usd REAL,
            duration_ms INTEGER NOT NULL DEFAULT 0,
            error_code INTEGER,
            usage_available INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    existing_columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(ai_usage)")
    }
    if "usage_available" not in existing_columns:
        connection.execute(
            "ALTER TABLE ai_usage ADD COLUMN usage_available "
            "INTEGER NOT NULL DEFAULT 0"
        )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ai_usage_created_account
        ON ai_usage(created_at, provider, account_alias)
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS provider_rate_limits (
            provider TEXT NOT NULL,
            account_alias TEXT NOT NULL,
            observed_at TEXT NOT NULL,
            remaining_requests TEXT,
            remaining_tokens TEXT,
            reset_requests TEXT,
            reset_tokens TEXT,
            retry_after TEXT,
            PRIMARY KEY (provider, account_alias)
        )
        """
    )
    return connection


@contextmanager
def _database():
    connection = _connect()
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def load_json_setting(name: str) -> dict[str, Any]:
    raw_value = os.getenv(name)
    if not raw_value:
        return {}
    try:
        value = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must contain valid JSON.") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object.")
    return value


def _cost_for(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float | None:
    pricing = load_json_setting("AI_MODEL_PRICING_JSON")
    model_pricing = pricing.get(f"{provider}:{model}")
    if not isinstance(model_pricing, dict):
        return None

    input_price = model_pricing.get("input_per_million_usd")
    output_price = model_pricing.get("output_per_million_usd")
    if not isinstance(input_price, (int, float)) or not isinstance(
        output_price, (int, float)
    ):
        return None
    if (
        not math.isfinite(input_price)
        or not math.isfinite(output_price)
        or input_price < 0
        or output_price < 0
    ):
        raise ValueError("AI model prices must be finite and non-negative.")
    return (
        input_tokens * input_price + output_tokens * output_price
    ) / 1_000_000


def _record_usage_sync(
    *,
    provider: str,
    account_alias: str,
    model: str,
    operation: str,
    status: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    usage_available: bool = False,
    duration_ms: int = 0,
    error_code: int | None = None,
    rate_limits: dict[str, str | None] | None = None,
) -> None:
    created_at = datetime.now(timezone.utc).isoformat()
    estimated_cost = (
        _cost_for(provider, model, input_tokens, output_tokens)
        if usage_available
        else None
    )
    with _database() as connection:
        connection.execute(
            """
            INSERT INTO ai_usage (
                created_at, provider, account_alias, model, operation,
                status, input_tokens, output_tokens, estimated_cost_usd,
                duration_ms, error_code, usage_available
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                provider,
                account_alias,
                model,
                operation,
                status,
                input_tokens,
                output_tokens,
                estimated_cost,
                duration_ms,
                error_code,
                int(usage_available),
            ),
        )
        if rate_limits:
            connection.execute(
                """
                INSERT INTO provider_rate_limits (
                    provider, account_alias, observed_at,
                    remaining_requests, remaining_tokens, reset_requests,
                    reset_tokens, retry_after
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider, account_alias) DO UPDATE SET
                    observed_at = excluded.observed_at,
                    remaining_requests = excluded.remaining_requests,
                    remaining_tokens = excluded.remaining_tokens,
                    reset_requests = excluded.reset_requests,
                    reset_tokens = excluded.reset_tokens,
                    retry_after = excluded.retry_after
                """,
                (
                    provider,
                    account_alias,
                    created_at,
                    rate_limits.get("remaining_requests"),
                    rate_limits.get("remaining_tokens"),
                    rate_limits.get("reset_requests"),
                    rate_limits.get("reset_tokens"),
                    rate_limits.get("retry_after"),
                ),
            )


async def record_usage(**values: Any) -> None:
    await asyncio.to_thread(_record_usage_sync, **values)


def _monthly_usage_sync(
    provider: str,
    account_alias: str,
    month: str,
) -> tuple[float, int, int]:
    with _database() as connection:
        row = connection.execute(
            """
            SELECT COALESCE(SUM(estimated_cost_usd), 0) AS spend,
                   COUNT(*) AS requests
            FROM ai_usage
            WHERE provider = ?
              AND account_alias = ?
              AND substr(created_at, 1, 7) = ?
              AND status = 'success'
            """,
            (provider, account_alias, month),
        ).fetchone()
        unknown_costs = connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM ai_usage
            WHERE provider = ?
              AND account_alias = ?
              AND substr(created_at, 1, 7) = ?
              AND status = 'success'
              AND estimated_cost_usd IS NULL
            """,
            (provider, account_alias, month),
        ).fetchone()["count"]
    return float(row["spend"]), int(row["requests"]), int(unknown_costs)


async def monthly_usage(
    provider: str,
    account_alias: str,
    month: str,
) -> tuple[float, int, int]:
    return await asyncio.to_thread(
        _monthly_usage_sync, provider, account_alias, month
    )


def _usage_report_sync(month: str) -> list[dict[str, Any]]:
    with _database() as connection:
        rows = connection.execute(
            """
            SELECT provider, account_alias, model, operation, status,
                   COUNT(*) AS calls,
                   SUM(input_tokens) AS input_tokens,
                   SUM(output_tokens) AS output_tokens,
                   SUM(estimated_cost_usd) AS estimated_cost_usd,
                   SUM(CASE WHEN estimated_cost_usd IS NULL
                            AND status = 'success' THEN 1 ELSE 0 END)
                       AS unpriced_calls,
                   AVG(duration_ms) AS average_duration_ms,
                   MAX(created_at) AS last_used_at
            FROM ai_usage
            WHERE substr(created_at, 1, 7) = ?
            GROUP BY provider, account_alias, model, operation, status
            ORDER BY provider, account_alias, model, operation, status
            """,
            (month,),
        ).fetchall()
    return [dict(row) for row in rows]


async def usage_report(month: str) -> list[dict[str, Any]]:
    return await asyncio.to_thread(_usage_report_sync, month)


def _rate_limit_report_sync() -> list[dict[str, Any]]:
    with _database() as connection:
        rows = connection.execute(
            """
            SELECT provider, account_alias, observed_at, remaining_requests,
                   remaining_tokens, reset_requests, reset_tokens, retry_after
            FROM provider_rate_limits
            ORDER BY provider, account_alias
            """
        ).fetchall()
    return [dict(row) for row in rows]


async def rate_limit_report() -> list[dict[str, Any]]:
    return await asyncio.to_thread(_rate_limit_report_sync)


def configured_accounts() -> list[dict[str, str]]:
    accounts = []
    for provider in ("gemini", "groq"):
        configured = load_json_setting(f"{provider.upper()}_ACCOUNTS_JSON")
        if configured:
            accounts.extend(
                {"provider": provider, "account_alias": str(alias)}
                for alias in configured
            )
        elif os.getenv(f"{provider.upper()}_API_KEY"):
            accounts.append(
                {"provider": provider, "account_alias": "default"}
            )
    return accounts


async def account_monthly_usage(
    provider: str,
    account_alias: str,
    month: str,
) -> dict[str, Any]:
    spend, requests, unpriced_calls = await monthly_usage(
        provider, account_alias, month
    )
    budgets = load_json_setting("AI_ACCOUNT_MONTHLY_BUDGETS_JSON")
    budget = budgets.get(f"{provider}:{account_alias}")
    if budget is not None and (
        not isinstance(budget, (int, float))
        or not math.isfinite(budget)
        or budget < 0
    ):
        raise ValueError(
            "AI_ACCOUNT_MONTHLY_BUDGETS_JSON values must be non-negative numbers."
        )
    valid_budget = float(budget) if budget is not None else None
    return {
        "provider": provider,
        "account_alias": account_alias,
        "month": month,
        "successful_requests": requests,
        "estimated_spend_usd": spend,
        "unpriced_successful_requests": unpriced_calls,
        "monthly_budget_usd": valid_budget,
        "estimated_remaining_budget_usd": (
            max(0.0, valid_budget - spend)
            if valid_budget is not None and unpriced_calls == 0
            else None
        ),
    }
