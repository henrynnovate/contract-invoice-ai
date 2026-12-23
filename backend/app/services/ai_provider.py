import os
from functools import lru_cache

from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import AsyncOpenAI

load_dotenv()


@lru_cache(maxsize=4)
def _gemini_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


@lru_cache(maxsize=4)
def _groq_client(api_key: str) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )


async def generate_json(
    prompt: str,
    *,
    gemini_model: str,
    groq_model: str,
) -> str | None:
    provider = os.getenv("AI_PROVIDER", "gemini").strip().lower()

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is required when AI_PROVIDER=gemini."
            )

        response = await _gemini_client(api_key).aio.models.generate_content(
            model=os.getenv("GEMINI_MODEL", gemini_model),
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0,
            ),
        )
        return response.text

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is required when AI_PROVIDER=groq."
            )

        response = await _groq_client(api_key).chat.completions.create(
            model=os.getenv("GROQ_MODEL", groq_model),
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0,
        )
        return response.choices[0].message.content

    raise ValueError(
        f"Unsupported AI_PROVIDER {provider!r}; choose 'gemini' or 'groq'."
    )
