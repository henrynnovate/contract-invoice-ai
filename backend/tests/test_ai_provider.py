import asyncio
from types import SimpleNamespace

import pytest

from app.services import ai_provider


def test_generate_json_uses_gemini_when_selected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    class FakeGeminiClient:
        class Aio:
            class Models:
                async def generate_content(self, **kwargs):
                    calls.append(kwargs)
                    return SimpleNamespace(text='{"ok": true}')

            models = Models()

        aio = Aio()

    monkeypatch.setenv("AI_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(ai_provider, "_gemini_client", lambda _: FakeGeminiClient())

    result = asyncio.run(
        ai_provider.generate_json(
            "prompt",
            gemini_model="test-gemini-model",
            groq_model="test-groq-model",
        )
    )

    assert result == '{"ok": true}'
    assert calls[0]["model"] == "test-gemini-model"


def test_generate_json_uses_groq_when_selected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    class FakeGroqClient:
        class Chat:
            class Completions:
                async def create(self, **kwargs):
                    calls.append(kwargs)
                    message = SimpleNamespace(content='{"ok": true}')
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=message)]
                    )

            completions = Completions()

        chat = Chat()

    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.setattr(ai_provider, "_groq_client", lambda _: FakeGroqClient())

    result = asyncio.run(
        ai_provider.generate_json(
            "prompt",
            gemini_model="test-gemini-model",
            groq_model="test-groq-model",
        )
    )

    assert result == '{"ok": true}'
    assert calls[0]["model"] == "test-groq-model"
    assert calls[0]["response_format"] == {"type": "json_object"}


def test_generate_json_rejects_unknown_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_PROVIDER", "unknown")

    with pytest.raises(ValueError, match="choose 'gemini' or 'groq'"):
        asyncio.run(
            ai_provider.generate_json(
                "prompt",
                gemini_model="test-gemini-model",
                groq_model="test-groq-model",
            )
        )
