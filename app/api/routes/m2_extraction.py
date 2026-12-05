"""M2: Invoice Data Extraction & FAISS Vector Similarity Search routes."""

from fastapi import APIRouter, Body, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.database import get_db
from app.core.models import User
from app.schemas.extraction import (
    ExtractionRequest,
    ExtractionResultResponse,
    SemanticSearchResponse,
)
from app.services.m2_extraction import (
    get_extraction_result,
    run_invoice_extraction,
    search_invoices_semantic,
)

router = APIRouter(prefix="/api/v1/extraction", tags=["M2: Invoice Data Extraction & FAISS"])


@router.get("/search", response_model=SemanticSearchResponse)
def semantic_search_invoices(
    q: str = Query(..., min_length=2, description="Semantic query (vendor, item, amount, etc.)"),
    top_k: int = Query(default=5, ge=1, le=20),
    current_user: User = Depends(get_current_user),
):
    """M2: Search indexed invoices using FAISS cosine similarity."""
    return search_invoices_semantic(query=q, top_k=top_k)


@router.post("/{invoice_id}", response_model=ExtractionResultResponse)
def extract_invoice(
    invoice_id: str,
    payload: ExtractionRequest | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """M2: Extract text + structured fields with Llama 3 AI Agent and index vector in FAISS."""
    override = payload.raw_text_override if payload else None
    return run_invoice_extraction(db=db, invoice_id=invoice_id, raw_text_override=override)


@router.get("/{invoice_id}", response_model=ExtractionResultResponse)
def fetch_extracted_invoice(
    invoice_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """M2: Retrieve previously extracted structured invoice data."""
    return get_extraction_result(db=db, invoice_id=invoice_id)
