import hmac
import os
import re
from datetime import datetime, timezone

from fastapi import APIRouter, Header, HTTPException

from app.services.ai_usage import (
    account_monthly_usage,
    configured_accounts,
    rate_limit_report,
    usage_report,
)

router = APIRouter(prefix="/usage", tags=["Usage"])


def _next_month(month: str) -> str:
    year, month_number = (int(value) for value in month.split("-"))
    if month_number == 12:
        reset = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        reset = datetime(year, month_number + 1, 1, tzinfo=timezone.utc)
    return reset.isoformat()


@router.get("/ai")
async def get_ai_usage(
    month: str | None = None,
    usage_token: str | None = Header(default=None, alias="X-AI-Usage-Token"),
):
    configured_token = os.getenv("AI_USAGE_ADMIN_TOKEN")
    if not configured_token:
        raise HTTPException(
            status_code=503,
            detail="AI usage reporting is disabled until AI_USAGE_ADMIN_TOKEN is configured.",
        )
    if not usage_token or not hmac.compare_digest(
        usage_token, configured_token
    ):
        raise HTTPException(
            status_code=401,
            detail="A valid AI usage admin token is required.",
        )

    month = month or datetime.now(timezone.utc).strftime("%Y-%m")
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month):
        raise HTTPException(
            status_code=400,
            detail="month must use YYYY-MM format.",
        )

    accounts = []
    for account in configured_accounts():
        accounts.append(
            await account_monthly_usage(
                account["provider"], account["account_alias"], month
            )
        )

    return {
        "month": month,
        "usage_window_resets_at": _next_month(month),
        "accounts": accounts,
        "model_usage": await usage_report(month),
        "latest_provider_rate_limits": await rate_limit_report(),
        "billing_note": (
            "Spend and remaining budget are estimates based on configured "
            "model pricing and successful response token usage. Provider "
            "billing dashboards are authoritative."
        ),
    }
