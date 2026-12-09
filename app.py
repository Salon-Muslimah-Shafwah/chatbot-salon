
"""API chatbot RAG Salon Muslimah Shafwah."""

import sys
import os
import asyncio
import logging
import math
import secrets
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal

from fastapi import (
    FastAPI,
    HTTPException,
    Depends,
    Request,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import (
    HTTPBearer,
    HTTPAuthorizationCredentials,
)
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from httpx import AsyncClient


# =========================================================
# PATH DAN KONFIGURASI
# =========================================================

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

load_dotenv(ROOT_DIR / ".env")

API_ACCESS_TOKEN = os.getenv("API_ACCESS_TOKEN", "").strip()
ADMIN_API_TOKEN = os.getenv("ADMIN_API_TOKEN", "").strip()
CHAT_RESPONSE_TIMEOUT = float(os.getenv("CHAT_RESPONSE_TIMEOUT", "15"))
if not math.isfinite(CHAT_RESPONSE_TIMEOUT) or CHAT_RESPONSE_TIMEOUT <= 0:
    raise ValueError("CHAT_RESPONSE_TIMEOUT harus berisi jumlah detik positif.")


# =========================================================
# IMPORT CHAT SERVICE
# =========================================================

from chat_service import chat, unavailable_response
from retriever import hybrid_search


# =========================================================
# FASTAPI
# =========================================================

async def warm_retrieval() -> None:
    try:
        await asyncio.to_thread(hybrid_search, "harga smoothing rambut", 1)
    except Exception:
        logging.exception("Pemanasan retrieval gagal.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncClient() as client:
        app.state.llm_client = client
        warmup = (
            asyncio.create_task(warm_retrieval())
            if os.getenv("RAG_WARMUP", "true").lower() == "true"
            else None
        )
        try:
            yield
        finally:
            if warmup is not None:
                warmup.cancel()
                with suppress(asyncio.CancelledError):
                    await warmup


app = FastAPI(
    title="Salon Muslimah Shafwah Chatbot API",
    description="REST API chatbot berbasis RAG dengan Authorization.",
    version="1.1.0",
    lifespan=lifespan,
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


class ReservationFormField(BaseModel):
    name: Literal["customer_name", "phone", "treatment", "visit_date"]
    label: str
    input_type: Literal["text", "tel", "date"]
    required: bool


class ReservationFormAction(BaseModel):
    type: Literal["reservation_form"]
    title: str
    fields: list[ReservationFormField]
    submit_label: str
    whatsapp_url: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    has_context: bool
    action: ReservationFormAction | None = None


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
    response_model_exclude_unset=True,
    dependencies=[
        Depends(require_api_token)
    ],
)
async def chat_endpoint(request: ChatRequest, http_request: Request):

    try:
        client = getattr(http_request.app.state, "llm_client", None)
        return await asyncio.wait_for(
            chat(request.message, client=client, response_timeout=CHAT_RESPONSE_TIMEOUT),
            timeout=CHAT_RESPONSE_TIMEOUT,
        )

    except asyncio.TimeoutError:
        logging.warning("Respons chat melewati batas %.1f detik.", CHAT_RESPONSE_TIMEOUT)
        return unavailable_response()

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except Exception:
        logging.exception(
            "Terjadi kesalahan pada endpoint chat."
        )

        raise HTTPException(
            status_code=500,
            detail="Aku belum bisa menjawab sekarang, Kak. Coba kirim lagi sebentar lagi, ya.",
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
