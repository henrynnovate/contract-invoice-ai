import asyncio
import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors as gemini_errors
from google.genai import types
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    RateLimitError,
)

from app.services.ai_usage import (
    account_monthly_usage,
    load_json_setting,
    record_usage,
)
from app.services.request_context import request_id

load_dotenv()
logger = logging.getLogger(__name__)

GEMINI_MAX_ATTEMPTS = 2
GEMINI_HTTP_TIMEOUT_MS = 45_000
GEMINI_RETRYABLE_STATUS_CODES = {429, 503}
GEMINI_RETRY_BASE_SECONDS = 1.0
GEMINI_RETRY_MAX_SECONDS = 4.0


@lru_cache(maxsize=16)
def _gemini_client(api_key: str) -> genai.Client:
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=GEMINI_HTTP_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=1)
        ),
    )


@lru_cache(maxsize=16)
def _groq_client(api_key: str) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )


@dataclass(frozen=True)
class ProviderAccount:
    provider: str
    alias: str
    api_key: str


_cooldowns: dict[str, float] = {}


class InvalidJSONOutputError(ValueError):
    """Raised when a provider returns text that contains no JSON object."""


class AIProviderUnavailableError(RuntimeError):
    """Raised when all available AI providers are transiently unavailable."""


def _accounts(provider: str) -> list[ProviderAccount]:
    variable = f"{provider.upper()}_ACCOUNTS_JSON"
    configured_accounts = load_json_setting(variable)
    if configured_accounts:
        accounts = []
        for alias, api_key in configured_accounts.items():
            if not isinstance(alias, str) or not alias.strip():
                raise ValueError(f"{variable} account names must be non-empty.")
            if not isinstance(api_key, str) or not api_key.strip():
                raise ValueError(f"{variable} keys must be non-empty strings.")
            accounts.append(
                ProviderAccount(provider, alias.strip(), api_key.strip())
            )
        return accounts

    api_key = os.getenv(f"{provider.upper()}_API_KEY")
    if not api_key:
        return []
    return [ProviderAccount(provider, "default", api_key)]


def _models(provider: str, task_default: str) -> list[str]:
    prefix = provider.upper()
    model_names = []
    single_model = os.getenv(f"{prefix}_MODEL")
    if single_model:
        model_names.append(single_model.strip())
    model_names.extend(
        model.strip()
        for model in os.getenv(f"{prefix}_MODELS", "").split(",")
        if model.strip()
    )
    model_names.append(task_default)
    return list(dict.fromkeys(model_names))


def _error_code(error: Exception) -> int | None:
    code = getattr(error, "code", None)
    if isinstance(code, int):
        return code
    status_code = getattr(error, "status_code", None)
    return status_code if isinstance(status_code, int) else None


def _is_transient(error: Exception) -> bool:
    # Older aiohttp releases can mask a Gemini timeout with this SDK lookup.
    # Allow the next configured provider to handle that request.
    if isinstance(error, AttributeError) and "aiohttp" in str(error) and "ClientConnectorDNSError" in str(error):
        return True
    if isinstance(error, gemini_errors.APIError):
        code = _error_code(error)
        return code == 429 or (code is not None and 500 <= code < 600)
    if isinstance(
        error,
        (APIConnectionError, APITimeoutError, RateLimitError, TimeoutError, ConnectionError),
    ):
        return True
    if isinstance(error, APIStatusError):
        code = _error_code(error)
        return code == 429 or (code is not None and code >= 500)

    module = type(error).__module__.lower()
    name = type(error).__name__.lower()
    is_transport_error = module.startswith(("httpx", "httpcore"))
    return is_transport_error and any(
        marker in name
        for marker in (
            "timeout",
            "network",
            "connect",
            "readerror",
            "writeerror",
            "remoteprotocol",
        )
    )


def _is_json_generation_failure(error: Exception) -> bool:
    if isinstance(error, InvalidJSONOutputError):
        return True
    if not isinstance(error, BadRequestError):
        return False
    message = str(error).lower()
    return (
        "failed to validate json" in message
        or "failed_generation" in message
    )


def _normalize_json_object(response_text: str | None) -> str:
    """Return a JSON object string, tolerating prose or Markdown fences."""

    if not response_text or not response_text.strip():
        raise InvalidJSONOutputError("AI provider returned an empty response.")

    text = response_text.strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = None
        decoder = json.JSONDecoder()
        for index, character in enumerate(text):
            if character != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(text[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                value = candidate
                break

    if not isinstance(value, dict):
        raise InvalidJSONOutputError(
            "AI provider response did not contain a JSON object."
        )
    return json.dumps(value, ensure_ascii=False)


def _cooldown_seconds(error: Exception) -> int:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {})
    retry_after = headers.get("retry-after") if headers else None
    if retry_after:
        try:
            return min(300, max(1, int(float(retry_after))))
        except (TypeError, ValueError):
            pass
    try:
        return min(
            300,
            max(1, int(os.getenv("AI_PROVIDER_COOLDOWN_SECONDS", "60"))),
        )
    except ValueError:
        return 60


def _tokens_from_response(
    provider: str,
    response: Any,
) -> tuple[int, int, bool]:
    if provider == "groq":
        usage = getattr(response, "usage", None)
        if usage is None:
            return 0, 0, False
        return (
            int(getattr(usage, "prompt_tokens", 0) or 0),
            int(getattr(usage, "completion_tokens", 0) or 0),
            True,
        )

    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return 0, 0, False
    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    output_tokens += int(getattr(usage, "thoughts_token_count", 0) or 0)
    return input_tokens, output_tokens, True


def _rate_limit_headers(headers: Any) -> dict[str, str | None] | None:
    if not headers:
        return None

    def get_header(name: str) -> str | None:
        value = headers.get(name)
        return str(value) if value is not None else None

    names = {
        "remaining_requests": "x-ratelimit-remaining-requests",
        "remaining_tokens": "x-ratelimit-remaining-tokens",
        "reset_requests": "x-ratelimit-reset-requests",
        "reset_tokens": "x-ratelimit-reset-tokens",
        "retry_after": "retry-after",
    }
    result = {key: get_header(name) for key, name in names.items()}
    return result if any(value is not None for value in result.values()) else None


def _safe_limit(value: str | None) -> str:
    """Log only short numeric limit values, never arbitrary response text."""
    if value is None:
        return "-"
    value = value.strip()
    return value if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:ms|s|m|h)?", value) else "-"


async def _generate_gemini_content(
    account: ProviderAccount,
    model: str,
    prompt: str,
    operation: str,
) -> Any:
    for attempt in range(1, GEMINI_MAX_ATTEMPTS + 1):
        try:
            response = await _gemini_client(
                account.api_key
            ).aio.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0,
                ),
            )
            return response
        except asyncio.CancelledError:
            raise
        except gemini_errors.APIError as exc:
            status_code = _error_code(exc)
            if (
                status_code not in GEMINI_RETRYABLE_STATUS_CODES
                or attempt == GEMINI_MAX_ATTEMPTS
            ):
                raise

            delay_cap = min(
                GEMINI_RETRY_MAX_SECONDS,
                GEMINI_RETRY_BASE_SECONDS * (2 ** (attempt - 1)),
            )
            delay = delay_cap + random.uniform(0, min(0.25, delay_cap / 4))
            logger.warning(
                "Gemini retry scheduled: request_id=%s operation=%s model=%s "
                "attempt=%s error_code=%s delay_ms=%s",
                request_id.get(), operation, model, attempt, status_code, int(delay * 1000),
            )
            await asyncio.sleep(delay)

    raise RuntimeError("Gemini retry loop ended unexpectedly.")


async def _call_provider(
    account: ProviderAccount,
    model: str,
    prompt: str,
    response_schema: dict[str, Any] | None = None,
    operation: str = "generate_json",
) -> tuple[str | None, Any, dict[str, str | None] | None]:
    if account.provider == "gemini":
        response = await _generate_gemini_content(
            account=account,
            model=model,
            prompt=prompt,
            operation=operation,
        )
        http_response = getattr(response, "sdk_http_response", None)
        headers = getattr(http_response, "headers", None)
        return response.text, response, _rate_limit_headers(headers)

    request_options: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Return one JSON object that exactly follows the requested output format.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
    }
    is_gpt_oss = model in {
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
    }
    if is_gpt_oss:
        # Keep reasoning out of the JSON payload and leave more of the output
        # budget for large document extractions.
        request_options["reasoning_effort"] = "low"
        # reasoning_format is Groq-specific and is not a named parameter in
        # every OpenAI SDK version, so send it through the passthrough body.
        request_options["extra_body"] = {"reasoning_format": "hidden"}

    uses_strict_schema = bool(response_schema and is_gpt_oss)
    if uses_strict_schema:
        request_options["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "document_analysis",
                "strict": True,
                "schema": response_schema,
            },
        }
    else:
        request_options["response_format"] = {"type": "json_object"}

    completions = _groq_client(
        account.api_key
    ).chat.completions.with_raw_response
    try:
        raw_response = await completions.create(**request_options)
    except BadRequestError as exc:
        # Groq may return failed_generation even for a supported schema. Step
        # down to JSON Object Mode, then prompt-guided text generation, before
        # moving on to a different model or provider.
        if not uses_strict_schema or not _is_json_generation_failure(exc):
            raise
        request_options["response_format"] = {"type": "json_object"}
        try:
            raw_response = await completions.create(**request_options)
        except BadRequestError as json_exc:
            if not _is_json_generation_failure(json_exc):
                raise
            request_options.pop("response_format", None)
            raw_response = await completions.create(**request_options)
    response = raw_response.parse()
    return (
        response.choices[0].message.content,
        response,
        _rate_limit_headers(raw_response.headers),
    )


async def _within_budget(account: ProviderAccount, model: str) -> bool:
    budgets = load_json_setting("AI_ACCOUNT_MONTHLY_BUDGETS_JSON")
    budget = budgets.get(f"{account.provider}:{account.alias}")
    if budget is None:
        return True
    if (
        not isinstance(budget, (int, float))
        or not isfinite(budget)
        or budget < 0
    ):
        raise ValueError(
            "AI_ACCOUNT_MONTHLY_BUDGETS_JSON values must be non-negative numbers."
        )

    current_month = time.strftime("%Y-%m", time.gmtime())
    usage = await account_monthly_usage(
        account.provider, account.alias, current_month
    )
    spend = usage["estimated_spend_usd"]
    unpriced_calls = usage["unpriced_successful_requests"]
    pricing = load_json_setting("AI_MODEL_PRICING_JSON")
    model_price = pricing.get(f"{account.provider}:{model}")
    if (
        not isinstance(model_price, dict)
        or not isinstance(model_price.get("input_per_million_usd"), (int, float))
        or not isinstance(model_price.get("output_per_million_usd"), (int, float))
        or not isfinite(model_price["input_per_million_usd"])
        or not isfinite(model_price["output_per_million_usd"])
        or model_price["input_per_million_usd"] < 0
        or model_price["output_per_million_usd"] < 0
        or unpriced_calls
    ):
        return False
    return spend < float(budget)


async def _record_usage_with_timing(**values: Any) -> None:
    await record_usage(**values)


async def generate_json(
    prompt: str,
    *,
    gemini_model: str,
    groq_model: str,
    operation: str = "generate_json",
    response_schema: dict[str, Any] | None = None,
) -> str | None:
    preferred_provider = os.getenv("AI_PROVIDER", "gemini").strip().lower()
    if preferred_provider not in {"gemini", "groq"}:
        raise ValueError(
            f"Unsupported AI_PROVIDER {preferred_provider!r}; "
            "choose 'gemini' or 'groq'."
        )

    provider_order = [preferred_provider]
    provider_order.append("groq" if preferred_provider == "gemini" else "gemini")
    defaults = {"gemini": gemini_model, "groq": groq_model}
    candidates = [
        (account, model)
        for provider in provider_order
        for account in _accounts(provider)
        for model in _models(provider, defaults[provider])
    ]
    if not candidates:
        raise RuntimeError(
            "Configure at least one Gemini or Groq API key/account."
        )

    last_error: Exception | None = None
    had_transient_failure = False
    now = time.monotonic()
    skipped_cooldowns = []
    skipped_budgets = []

    for candidate_number, (account, model) in enumerate(candidates, start=1):
        candidate_id = f"{account.provider}:{account.alias}:{model}"
        cooldown_until = _cooldowns.get(candidate_id, 0)
        if cooldown_until > now:
            skipped_cooldowns.append(candidate_id)
            logger.warning(
                "AI candidate skipped: request_id=%s operation=%s candidate=%s/%s "
                "provider=%s model=%s reason=cooldown remaining_ms=%s",
                request_id.get(), operation, candidate_number, len(candidates),
                account.provider, model, int((cooldown_until - now) * 1000),
            )
            continue
        if not await _within_budget(account, model):
            skipped_budgets.append(candidate_id)
            logger.warning(
                "AI candidate skipped: request_id=%s operation=%s candidate=%s/%s "
                "provider=%s model=%s reason=budget",
                request_id.get(), operation, candidate_number, len(candidates),
                account.provider, model,
            )
            continue

        started = time.monotonic()
        logger.warning(
            "AI candidate started: request_id=%s operation=%s candidate=%s/%s "
            "provider=%s model=%s",
            request_id.get(), operation, candidate_number, len(candidates),
            account.provider, model,
        )
        try:
            response_text, response, rate_limits = await _call_provider(
                account,
                model,
                prompt,
                response_schema,
                operation=operation,
            )
            response_text = _normalize_json_object(response_text)
            input_tokens, output_tokens, usage_available = _tokens_from_response(
                account.provider, response
            )
            call_duration_ms = int((time.monotonic() - started) * 1000)
            await _record_usage_with_timing(
                provider=account.provider,
                account_alias=account.alias,
                model=model,
                operation=operation,
                status="success",
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                usage_available=usage_available,
                duration_ms=call_duration_ms,
                rate_limits=rate_limits,
            )
            _cooldowns.pop(candidate_id, None)
            logger.warning(
                "AI candidate succeeded: request_id=%s operation=%s provider=%s model=%s "
                "duration_ms=%s input_tokens=%s output_tokens=%s usage_available=%s",
                request_id.get(), operation, account.provider, model, call_duration_ms,
                input_tokens, output_tokens, usage_available,
            )
            return response_text
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            last_error = exc
            transient = _is_transient(exc)
            had_transient_failure = had_transient_failure or transient
            json_failure = _is_json_generation_failure(exc)
            call_duration_ms = int((time.monotonic() - started) * 1000)
            limits = _rate_limit_headers(
                getattr(getattr(exc, "response", None), "headers", None)
            ) or {}
            logger.warning(
                "AI provider call failed: request_id=%s provider=%s account=%s model=%s operation=%s "
                "error_type=%s error_code=%s duration_ms=%s "
                "retry_after=%s remaining_requests=%s remaining_tokens=%s "
                "reset_requests=%s reset_tokens=%s",
                request_id.get(),
                account.provider,
                account.alias,
                model,
                operation,
                type(exc).__name__,
                _error_code(exc),
                call_duration_ms,
                _safe_limit(limits.get("retry_after")),
                _safe_limit(limits.get("remaining_requests")),
                _safe_limit(limits.get("remaining_tokens")),
                _safe_limit(limits.get("reset_requests")),
                _safe_limit(limits.get("reset_tokens")),
            )
            await _record_usage_with_timing(
                provider=account.provider,
                account_alias=account.alias,
                model=model,
                operation=operation,
                status=(
                    "unavailable"
                    if transient
                    else "invalid_output"
                    if json_failure
                    else "error"
                ),
                duration_ms=call_duration_ms,
                error_code=_error_code(exc),
                rate_limits=limits or None,
            )
            if not transient and not json_failure:
                raise
            _cooldowns[candidate_id] = (
                time.monotonic() + _cooldown_seconds(exc)
            )

    if last_error is not None:
        logger.warning(
            "AI candidates exhausted: request_id=%s operation=%s failures=present "
            "skipped_cooldowns=%s skipped_budgets=%s",
            request_id.get(), operation, len(skipped_cooldowns), len(skipped_budgets),
        )
        if had_transient_failure:
            raise AIProviderUnavailableError(
                "All eligible AI providers are temporarily unavailable."
            ) from last_error
        raise RuntimeError(
            "All eligible AI provider accounts and models failed or were unavailable."
        ) from last_error
    if skipped_budgets:
        raise RuntimeError(
            "No AI provider account is eligible under the configured "
            "monthly budgets and model pricing."
        )
    if skipped_cooldowns:
        logger.warning(
            "AI provider calls skipped during cooldown: request_id=%s operation=%s candidates=%s",
            request_id.get(),
            operation,
            len(skipped_cooldowns),
        )
        raise AIProviderUnavailableError(
            "All configured AI provider accounts and models are cooling down."
        )
    raise RuntimeError("No eligible AI provider account or model is configured.")
