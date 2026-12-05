"""FastAPI application entrypoint for Invoice Verification & Processing AI Agent."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import auth, m1_collection, m2_extraction, m3_verification
from app.core.config import settings
from app.core.database import init_db
from app.services.embedding_faiss import faiss_store


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize storage directories, database schema, and FAISS index on startup."""
    settings.ensure_directories()
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Backend API & AI Agent for Invoice Verification & Processing "
        "(M1: Invoice Collection, M2: Data Extraction + FAISS Embeddings, "
        "M3: Error Detection + Llama 3 + ReportLab PDF)."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(m1_collection.router)
app.include_router(m2_extraction.router)
app.include_router(m3_verification.router)


@app.get("/health", tags=["Health"])
def health_check():
    """Service health and FAISS index readiness check."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "llm_provider": settings.llm_provider,
        "faiss_indexed_vectors": faiss_store.total_vectors,
    }
