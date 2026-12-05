"""M1: Invoice Collection API routes."""

from fastapi import APIRouter, Depends, File, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.database import get_db
from app.core.models import User
from app.schemas.invoice import (
    BatchUploadResponse,
    InvoiceListResponse,
    InvoiceRecord,
    InvoiceUploadResponse,
)
from app.services.m1_collection import (
    collect_invoice_file,
    delete_invoice,
    get_invoice_or_404,
    list_invoices,
)

router = APIRouter(prefix="/api/v1/invoices", tags=["M1: Invoice Collection"])


@router.post("/upload", response_model=InvoiceUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_invoice(
    file: UploadFile = File(..., description="Invoice document (PDF or PNG/JPG/TIFF/WEBP image)"),
    source_channel: str = Query(default="web_upload", max_length=60),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """M1: Upload a single PDF or image invoice for collection and SHA-256 deduplication."""
    invoice, is_duplicate = await collect_invoice_file(
        db=db,
        upload=file,
        user_id=current_user.id,
        source_channel=source_channel,
    )
    msg = (
        f"Invoice collected (exact binary duplicate of {invoice.exact_duplicate_of_id})."
        if is_duplicate
        else "Invoice collected successfully."
    )
    return InvoiceUploadResponse(
        message=msg,
        invoice=InvoiceRecord.model_validate(invoice),
        is_exact_file_duplicate=is_duplicate,
    )


@router.post("/batch-upload", response_model=BatchUploadResponse, status_code=status.HTTP_201_CREATED)
async def batch_upload_invoices(
    files: list[UploadFile] = File(..., description="Multiple PDF or image invoices"),
    source_channel: str = Query(default="batch_upload", max_length=60),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """M1: Upload multiple PDF/image invoices in a single batch."""
    results: list[InvoiceUploadResponse] = []
    duplicates = 0
    for upload in files:
        invoice, is_dup = await collect_invoice_file(
            db=db,
            upload=upload,
            user_id=current_user.id,
            source_channel=source_channel,
        )
        if is_dup:
            duplicates += 1
        results.append(
            InvoiceUploadResponse(
                message="Duplicate file hash detected." if is_dup else "Invoice collected.",
                invoice=InvoiceRecord.model_validate(invoice),
                is_exact_file_duplicate=is_dup,
            )
        )
    return BatchUploadResponse(
        total_uploaded=len(results),
        duplicates_detected=duplicates,
        invoices=results,
    )


@router.get("", response_model=InvoiceListResponse)
def get_invoices(
    status_filter: str | None = Query(default=None, alias="status"),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """M1: List collected invoices with optional status filter and pagination."""
    total, items = list_invoices(db=db, status_filter=status_filter, skip=skip, limit=limit)
    return InvoiceListResponse(
        total=total,
        items=[InvoiceRecord.model_validate(inv) for inv in items],
    )


@router.get("/{invoice_id}", response_model=InvoiceRecord)
def get_invoice(
    invoice_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """M1: Retrieve metadata for a collected invoice."""
    invoice = get_invoice_or_404(db, invoice_id)
    return InvoiceRecord.model_validate(invoice)


@router.delete("/{invoice_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_invoice(
    invoice_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """M1: Delete an invoice, its stored file, and its FAISS index entry."""
    delete_invoice(db, invoice_id)
