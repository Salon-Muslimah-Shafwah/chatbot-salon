
"""API chatbot RAG Salon Muslimah Shafwah."""

import sys
import os
import asyncio
import logging
import secrets
from pathlib import Path

from fastapi import (
    FastAPI,
    HTTPException,
    Depends,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import (
    HTTPBearer,
    HTTPAuthorizationCredentials,
)
from pydantic import BaseModel, Field
from dotenv import load_dotenv


# =========================================================
# PATH DAN KONFIGURASI
# =========================================================

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

load_dotenv(ROOT_DIR / ".env")

API_ACCESS_TOKEN = os.getenv("API_ACCESS_TOKEN", "").strip()
ADMIN_API_TOKEN = os.getenv("ADMIN_API_TOKEN", "").strip()


# =========================================================
# IMPORT CHAT SERVICE
# =========================================================

from chat_service import (
    chat,
    LLMConfigurationError,
    LLMAPIError,
)


# =========================================================
# FASTAPI
# =========================================================

app = FastAPI(
    title="Salon Muslimah Shafwah Chatbot API",
    description="REST API chatbot berbasis RAG dengan Authorization.",
    version="1.1.0",
)

bearer_scheme = HTTPBearer(
    auto_error=False,
    scheme_name="BearerAuth",
    description="Masukkan API_ACCESS_TOKEN atau ADMIN_API_TOKEN.",
)


# =========================================================
# CORS
# =========================================================

origins = [
    origin.strip()
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:5173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=[
        "Authorization",
        "Content-Type",
    ],
)


# =========================================================
# REQUEST DAN RESPONSE
# =========================================================

class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Pertanyaan customer",
    )


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    has_context: bool


# =========================================================
# AUTHORIZATION
# =========================================================

def verify_token(
    credentials: HTTPAuthorizationCredentials | None,
    expected_token: str,
    token_name: str,
):
    # Pastikan token sudah dikonfigurasi
    if not expected_token:
        logging.error(
            "%s belum dikonfigurasi di .env",
            token_name,
        )

        raise HTTPException(
            status_code=503,
            detail="Konfigurasi akses API belum tersedia.",
        )

    # Pastikan Authorization dikirim
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Authorization Bearer Token diperlukan.",
            headers={
                "WWW-Authenticate": "Bearer"
            },
        )

    # Pastikan menggunakan skema Bearer
    if credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=401,
            detail="Skema Authorization tidak valid.",
            headers={
                "WWW-Authenticate": "Bearer"
            },
        )

    # Bandingkan token dengan aman
    if not secrets.compare_digest(
        credentials.credentials,
        expected_token,
    ):
        raise HTTPException(
            status_code=401,
            detail="Authorization Token tidak valid.",
            headers={
                "WWW-Authenticate": "Bearer"
            },
        )


async def require_api_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(
        bearer_scheme
    ),
):
    verify_token(
        credentials,
        API_ACCESS_TOKEN,
        "API_ACCESS_TOKEN",
    )


async def require_admin_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(
        bearer_scheme
    ),
):
    verify_token(
        credentials,
        ADMIN_API_TOKEN,
        "ADMIN_API_TOKEN",
    )


# =========================================================
# PUBLIC ENDPOINT
# =========================================================

@app.get("/")
async def root():
    return {
        "message": "Salon Muslimah Shafwah Chatbot API",
        "status": "running",
    }


@app.get("/api/health")
async def health():
    return {
        "status": "healthy",
        "service": "salon-shafwah-chatbot",
    }


# =========================================================
# CHATBOT ENDPOINT
# =========================================================

@app.post(
    "/api/chat",
    response_model=ChatResponse,
    dependencies=[
        Depends(require_api_token)
    ],
)
async def chat_endpoint(request: ChatRequest):

    try:
        result = await chat(request.message)

        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except LLMConfigurationError:
        logging.exception(
            "Konfigurasi LLM bermasalah."
        )

        raise HTTPException(
            status_code=503,
            detail="Layanan chatbot sedang tidak tersedia.",
        )

    except LLMAPIError:
        logging.exception(
            "Terjadi kesalahan saat mengakses LLM."
        )

        raise HTTPException(
            status_code=502,
            detail="Maaf, chatbot sedang mengalami gangguan. Silakan coba lagi.",
        )

    except Exception:
        logging.exception(
            "Terjadi kesalahan pada endpoint chat."
        )

        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan pada server chatbot.",
        )


# =========================================================
# ADMIN ENDPOINT: TEST RETRIEVAL
# =========================================================

@app.post(
    "/api/test-retrieval",
    dependencies=[
        Depends(require_admin_token)
    ],
)
async def test_retrieval(request: ChatRequest):

    from retriever import retrieve

    try:
        results = await asyncio.to_thread(
            retrieve,
            request.message,
        )

        return {
            "question": request.message,
            "total_results": len(results),
            "results": [
                {
                    "id": item.get("id"),
                    "judul": item.get("metadata", {}).get("judul"),
                    "kategori": item.get("metadata", {}).get("kategori"),
                    "informasi": item.get("text"),
                    "distance": item.get("distance"),
                    "score": item.get(
                        "final_score",
                        item.get("score", 0),
                    ),
                    "source": item.get("source", []),
                }
                for item in results
            ],
        }

    except Exception:
        logging.exception(
            "Terjadi kesalahan pada test retrieval."
        )

        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan saat menguji retrieval.",
        )
