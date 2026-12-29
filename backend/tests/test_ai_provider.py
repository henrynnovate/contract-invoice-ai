import asyncio
import json
from types import SimpleNamespace

import pytest
from google.genai.errors import ServerError
from httpx2 import Request, Response
from openai import BadRequestError
from fastapi.testclient import TestClient

from app.services import ai_provider, ai_usage
from app.main import app

_real_budget_check = ai_provider._within_budget


@pytest.mark.parametrize("status_code", [429, 503])
def test_gemini_retries_transient_errors_once_with_bounded_backoff(
    status_code: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    errors = [ServerError(status_code, {"error": {"code": status_code}}, None)]
    calls = []
    delays = []

    class FakeModels:
        async def generate_content(self, **kwargs):
            calls.append(kwargs)
            if errors:
                raise errors.pop(0)
            return SimpleNamespace(text='{"ok": true}')

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(models=FakeModels())
    )

    async def fake_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(ai_provider, "_gemini_client", lambda _: fake_client)
    monkeypatch.setattr(ai_provider.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(ai_provider.random, "uniform", lambda *_: 0)

    response = asyncio.run(
        ai_provider._generate_gemini_content(
            ai_provider.ProviderAccount("gemini", "test", "test-key"),
            "gemini-model",
            "prompt",
            "document_extraction",
        )
    )

    assert response.text == '{"ok": true}'
    assert len(calls) == 2
    assert delays == [1]


def test_gemini_client_disables_implicit_sdk_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options = {}

    def fake_client(**kwargs):
        options.update(kwargs)
        return object()

    monkeypatch.setattr(ai_provider.genai, "Client", fake_client)
    ai_provider._gemini_client.cache_clear()
    try:
        ai_provider._gemini_client("test-key")
    finally:
        ai_provider._gemini_client.cache_clear()

    assert options["http_options"].timeout == 45_000
    assert options["http_options"].retry_options.attempts == 1


def _configure_accounts(monkeypatch, *providers: str) -> None:
    ai_provider._cooldowns.clear()
    accounts = {
        provider: [
            ai_provider.ProviderAccount(provider, "test", "test-key")
        ]
        for provider in providers
    }
    monkeypatch.setattr(
        ai_provider,
        "_accounts",
        lambda provider: accounts.get(provider, []),
    )
    monkeypatch.setattr(
        ai_provider,
        "_models",
        lambda provider, _: [f"{provider}-model"],
    )
    monkeypatch.setattr(ai_provider, "_within_budget", lambda *_: _async_true())


def test_document_request_logs_share_response_id(caplog: pytest.LogCaptureFixture) -> None:
    response = TestClient(app).post("/documents/reconcile")
    correlation_id = response.headers["X-Request-ID"]

    assert response.status_code == 422
    assert len(correlation_id) == 12
    assert f"Document request started: request_id={correlation_id}" in caplog.text
    assert f"Document request finished: request_id={correlation_id} status=422" in caplog.text


def test_rate_limit_log_values_reject_arbitrary_text() -> None:
    assert ai_provider._safe_limit("12.5s") == "12.5s"
    assert ai_provider._safe_limit("4m") == "4m"
    assert ai_provider._safe_limit("secret\nmessage") == "-"


async def _async_true() -> bool:
    return True


def test_generate_json_uses_preferred_groq_provider(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    _configure_accounts(monkeypatch, "groq")
    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.setenv(
        "AI_MODEL_PRICING_JSON",
        '{"groq:groq-model":{"input_per_million_usd":1,'
        '"output_per_million_usd":2}}',
    )
    monkeypatch.setenv("AI_USAGE_DB_PATH", str(tmp_path / "usage.sqlite3"))
    calls = []

    async def fake_call(
        account, model, prompt, response_schema=None, operation="generate_json"
    ):
        calls.append((account.provider, model, prompt))
        response = SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20)
        )
        return '{"ok": true}', response, {
            "remaining_requests": "98",
            "remaining_tokens": "7000",
            "reset_requests": "1d",
            "reset_tokens": "1m",
            "retry_after": None,
        }

    monkeypatch.setattr(ai_provider, "_call_provider", fake_call)

    result = asyncio.run(
        ai_provider.generate_json(
            "prompt",
            gemini_model="gemini-model",
            groq_model="groq-model",
            operation="test",
            response_schema={"type": "object"},
        )
    )

    assert result == '{"ok": true}'
    assert calls == [("groq", "groq-model", "prompt")]
    report = asyncio.run(ai_usage.usage_report("2026-12"))
    assert report[0]["input_tokens"] == 100
    assert report[0]["output_tokens"] == 20
    assert report[0]["estimated_cost_usd"] == pytest.approx(0.00014)
    limits = asyncio.run(ai_usage.rate_limit_report())
    assert limits[0]["remaining_requests"] == "98"


def test_generate_json_accepts_fenced_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    _configure_accounts(monkeypatch, "groq")
    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.setenv("AI_USAGE_DB_PATH", str(tmp_path / "usage.sqlite3"))

    async def fake_call(
        account, model, prompt, response_schema=None, operation="generate_json"
    ):
        response = SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=5)
        )
        return 'Here is the result:\n```json\n{"ok": true}\n```', response, None

    monkeypatch.setattr(ai_provider, "_call_provider", fake_call)

    result = asyncio.run(
        ai_provider.generate_json(
            "prompt",
            gemini_model="gemini-model",
            groq_model="groq-model",
        )
    )

    assert json.loads(result) == {"ok": True}


def test_groq_gpt_oss_uses_strict_json_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    class FakeRawResponse:
        headers = {}

        def parse(self):
            message = SimpleNamespace(content='{"ok": true}')
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message)]
            )

    class FakeCompletions:
        with_raw_response = None

        async def create(self, **kwargs):
            calls.append(kwargs)
            return FakeRawResponse()

    completions = FakeCompletions()
    completions.with_raw_response = completions
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    monkeypatch.setattr(
        ai_provider,
        "_groq_client",
        lambda _: fake_client,
    )

    asyncio.run(
        ai_provider._call_provider(
            ai_provider.ProviderAccount("groq", "test", "test-key"),
            "openai/gpt-oss-20b",
            "prompt",
            {"type": "object"},
        )
    )

    assert calls[0]["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "document_analysis",
            "strict": True,
            "schema": {"type": "object"},
        },
    }


def test_groq_strict_schema_failure_retries_in_json_object_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    class FakeRawResponse:
        headers = {}

        def parse(self):
            message = SimpleNamespace(content='{"ok": true}')
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message)]
            )

    class FakeCompletions:
        with_raw_response = None

        async def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise BadRequestError(
                    "Failed to validate JSON: failed_generation",
                    response=Response(
                        400,
                        request=Request(
                            "POST",
                            "https://api.groq.com/openai/v1/chat/completions",
                        ),
                    ),
                    body={"message": "Failed to validate JSON"},
                )
            return FakeRawResponse()

    completions = FakeCompletions()
    completions.with_raw_response = completions
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    monkeypatch.setattr(ai_provider, "_groq_client", lambda _: fake_client)

    content, _, _ = asyncio.run(
        ai_provider._call_provider(
            ai_provider.ProviderAccount("groq", "test", "test-key"),
            "openai/gpt-oss-20b",
            "prompt",
            {"type": "object"},
        )
    )

    assert content == '{"ok": true}'
    assert calls[0]["response_format"]["type"] == "json_schema"
    assert calls[1]["response_format"] == {"type": "json_object"}


def test_groq_json_modes_failure_retries_without_response_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    class FakeRawResponse:
        headers = {}

        def parse(self):
            message = SimpleNamespace(content='{"ok": true}')
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message)]
            )

    class FakeCompletions:
        with_raw_response = None

        async def create(self, **kwargs):
            calls.append(dict(kwargs))
            if len(calls) < 3:
                raise BadRequestError(
                    "Failed to validate JSON: failed_generation",
                    response=Response(
                        400,
                        request=Request(
                            "POST",
                            "https://api.groq.com/openai/v1/chat/completions",
                        ),
                    ),
                    body={"message": "Failed to validate JSON"},
                )
            return FakeRawResponse()

    completions = FakeCompletions()
    completions.with_raw_response = completions
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    monkeypatch.setattr(ai_provider, "_groq_client", lambda _: fake_client)

    content, _, _ = asyncio.run(
        ai_provider._call_provider(
            ai_provider.ProviderAccount("groq", "test", "test-key"),
            "openai/gpt-oss-20b",
            "prompt",
            {"type": "object"},
        )
    )

    assert content == '{"ok": true}'
    assert calls[0]["response_format"]["type"] == "json_schema"
    assert calls[1]["response_format"] == {"type": "json_object"}
    assert "response_format" not in calls[2]
    assert calls[2]["reasoning_effort"] == "low"
    assert calls[2]["extra_body"] == {"reasoning_format": "hidden"}


def test_generate_json_fails_over_on_gemini_503(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    _configure_accounts(monkeypatch, "gemini", "groq")
    monkeypatch.setenv("AI_PROVIDER", "gemini")
    monkeypatch.setenv("AI_USAGE_DB_PATH", str(tmp_path / "usage.sqlite3"))
    calls = []

    async def fake_call(
        account, model, prompt, response_schema=None, operation="generate_json"
    ):
        calls.append(account.provider)
        if account.provider == "gemini":
            raise ServerError(
                503,
                {"error": {"code": 503, "message": "Unavailable"}},
                None,
            )
        return '{"ok": true}', SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=3)
        ), None

    monkeypatch.setattr(ai_provider, "_call_provider", fake_call)

    result = asyncio.run(
        ai_provider.generate_json(
            "prompt",
            gemini_model="gemini-model",
            groq_model="groq-model",
        )
    )

    assert result == '{"ok": true}'
    assert calls == ["gemini", "groq"]
    report = asyncio.run(ai_usage.usage_report("2026-12"))
    assert [row["status"] for row in report] == ["unavailable", "success"]


def test_generate_json_raises_unavailable_when_gemini_exhausts_retries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _configure_accounts(monkeypatch, "gemini")
    monkeypatch.setenv("AI_PROVIDER", "gemini")
    monkeypatch.setenv("AI_USAGE_DB_PATH", str(tmp_path / "usage.sqlite3"))

    async def fail_with_503(
        account, model, prompt, response_schema=None, operation="generate_json"
    ):
        raise ServerError(
            503,
            {"error": {"code": 503, "message": "Unavailable"}},
            None,
        )

    monkeypatch.setattr(ai_provider, "_call_provider", fail_with_503)

    with pytest.raises(ai_provider.AIProviderUnavailableError):
        asyncio.run(
            ai_provider.generate_json(
                "prompt",
                gemini_model="gemini-model",
                groq_model="groq-model",
            )
        )

    report = asyncio.run(ai_usage.usage_report("2026-12"))
    assert report[0]["status"] == "unavailable"
    assert "provider=gemini" in caplog.text
    assert "error_type=ServerError error_code=503" in caplog.text
    assert "test-key" not in caplog.text


def test_generate_json_fails_over_on_groq_invalid_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    _configure_accounts(monkeypatch, "groq", "gemini")
    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.setenv("AI_USAGE_DB_PATH", str(tmp_path / "usage.sqlite3"))
    calls = []

    async def fake_call(
        account, model, prompt, response_schema=None, operation="generate_json"
    ):
        calls.append(account.provider)
        if account.provider == "groq":
            raise BadRequestError(
                "Error code: 400 - Failed to validate JSON. "
                "Please adjust your prompt.",
                response=Response(
                    400,
                    request=Request(
                        "POST",
                        "https://api.groq.com/openai/v1/chat/completions",
                    ),
                ),
                body={"message": "Failed to validate JSON"},
            )
        return '{"ok": true}', SimpleNamespace(
            usage_metadata=SimpleNamespace(
                prompt_token_count=12,
                candidates_token_count=3,
                thoughts_token_count=0,
            )
        ), None

    monkeypatch.setattr(ai_provider, "_call_provider", fake_call)

    result = asyncio.run(
        ai_provider.generate_json(
            "prompt",
            gemini_model="gemini-model",
            groq_model="groq-model",
            response_schema={"type": "object"},
        )
    )

    assert result == '{"ok": true}'
    assert calls == ["groq", "gemini"]
    report = asyncio.run(ai_usage.usage_report("2026-12"))
    assert {
        row["provider"]: row["status"] for row in report
    } == {
        "groq": "invalid_output",
        "gemini": "success",
    }


def test_budget_blocks_account_without_model_pricing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    _configure_accounts(monkeypatch, "groq")
    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.setenv("AI_MODEL_PRICING_JSON", "{}")
    monkeypatch.setenv(
        "AI_ACCOUNT_MONTHLY_BUDGETS_JSON",
        '{"groq:test":10}',
    )
    monkeypatch.setenv("AI_USAGE_DB_PATH", str(tmp_path / "usage.sqlite3"))
    monkeypatch.setattr(ai_provider, "_within_budget", _real_budget_check)

    with pytest.raises(RuntimeError, match="monthly budgets"):
        asyncio.run(
            ai_provider.generate_json(
                "prompt",
                gemini_model="gemini-model",
                groq_model="groq-model",
            )
        )
