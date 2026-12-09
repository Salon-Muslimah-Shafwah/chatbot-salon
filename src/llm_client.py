
"""Client untuk komunikasi dengan LLM API CosmosIn."""

import os
from contextlib import nullcontext
from pathlib import Path

import httpx
from dotenv import load_dotenv


# =========================================================
# KONFIGURASI ENVIRONMENT
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT_DIR / ".env"

load_dotenv(ENV_PATH)


# =========================================================
# CUSTOM EXCEPTIONS
# =========================================================

class LLMConfigurationError(Exception):
    """Konfigurasi LLM belum lengkap atau tidak valid."""


class LLMAPIError(Exception):
    """Terjadi kesalahan ketika menghubungi LLM API."""


# =========================================================
# MEMBACA KONFIGURASI LLM
# =========================================================

def get_llm_config() -> dict:
    """Membaca konfigurasi LLM dari file .env."""

    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv(
        "LLM_BASE_URL",
        "https://api.cosmosin.io/v1"
    ).strip()

    model = os.getenv(
        "LLM_MODEL",
        "deepseek-v4-flash"
    ).strip()

    if not api_key:
        raise LLMConfigurationError(
            "LLM_API_KEY belum diatur pada file .env."
        )

    if not base_url:
        raise LLMConfigurationError(
            "LLM_BASE_URL belum diatur pada file .env."
        )

    if not model:
        raise LLMConfigurationError(
            "LLM_MODEL belum diatur pada file .env."
        )

    try:
        temperature = float(
            os.getenv("LLM_TEMPERATURE", "0.3")
        )

        max_tokens = int(
            os.getenv("LLM_MAX_TOKENS", "800")
        )

        timeout = float(
            os.getenv("LLM_TIMEOUT", "60")
        )

    except ValueError as exc:
        raise LLMConfigurationError(
            "Nilai konfigurasi temperature, max_tokens, "
            "atau timeout tidak valid."
        ) from exc

    if not 0 <= temperature <= 2:
        raise LLMConfigurationError(
            "LLM_TEMPERATURE harus berada antara 0 sampai 2."
        )

    if max_tokens <= 0 or timeout <= 0:
        raise LLMConfigurationError(
            "LLM_MAX_TOKENS dan LLM_TIMEOUT harus lebih dari 0."
        )

    return {
        "api_key": api_key,
        "base_url": base_url.rstrip("/"),
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "timeout": timeout,
    }


# =========================================================
# MEMBENTUK ENDPOINT API
# =========================================================

def get_chat_completions_url(base_url: str) -> str:
    """Membentuk URL endpoint Chat Completions."""

    if base_url.endswith("/chat/completions"):
        return base_url

    return f"{base_url}/chat/completions"


# =========================================================
# MENGIRIM REQUEST KE LLM
# =========================================================

async def generate_response(
    messages: list[dict],
    *,
    client: httpx.AsyncClient | None = None,
) -> str:
    """
    Mengirim percakapan ke LLM CosmosIn.

    Menggunakan OpenAI-compatible Chat Completions API.

    Args:
        messages: Daftar pesan system, user, dan assistant.

    Returns:
        Jawaban teks dari model LLM.
    """

    config = get_llm_config()

    url = get_chat_completions_url(
        config["base_url"]
    )

    headers = {
        "Authorization": f"Bearer {config['api_key']}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": config["model"],
        "messages": messages,
        "temperature": config["temperature"],
        "max_tokens": config["max_tokens"],
        "stream": False,
    }

    try:
        client_context = httpx.AsyncClient() if client is None else nullcontext(client)
        async with client_context as active_client:

            response = await active_client.post(
                url,
                headers=headers,
                json=payload,
                timeout=config["timeout"],
            )

            response.raise_for_status()

            result = response.json()

    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code

        # Detail error hanya untuk log server,
        # jangan tampilkan API key atau detail sensitif.
        detail = exc.response.text[:500]

        raise LLMAPIError(
            f"LLM API mengembalikan HTTP {status_code}: "
            f"{detail}"
        ) from exc

    except httpx.RequestError as exc:
        raise LLMAPIError(
            f"Gagal menghubungi LLM API: {exc}"
        ) from exc

    except ValueError as exc:
        raise LLMAPIError(
            "Respons LLM API bukan JSON yang valid."
        ) from exc

    # =====================================================
    # MEMBACA HASIL RESPONS
    # =====================================================

    try:
        answer = result["choices"][0]["message"]["content"]

        if not isinstance(answer, str):
            raise ValueError(
                "Format jawaban bukan teks."
            )

        answer = answer.strip()

        if not answer:
            raise ValueError(
                "LLM mengembalikan jawaban kosong."
            )

        return answer

    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise LLMAPIError(
            "Format respons LLM tidak sesuai dengan "
            "format OpenAI Chat Completions."
        ) from exc
