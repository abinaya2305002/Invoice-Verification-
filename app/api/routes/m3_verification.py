"""M3: Error Detection, AI Verification & ReportLab PDF Report routes."""

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.database import get_db
from app.core.models import User
from app.schemas.verification import VerificationResultResponse
from app.services.m3_error_detection import get_verification_result, run_error_detection
from app.services.report_generator import generate_verification_pdf_report

router = APIRouter(prefix="/api/v1/verification", tags=["M3: Error Detection & Audit Reports"])


@router.post("/{invoice_id}", response_model=VerificationResultResponse)
def verify_invoice(
    invoice_id: str,
    auto_extract: bool = Query(
        default=True,
        description="Automatically run M2 extraction if invoice has not been extracted yet.",
    ),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """M3: Run duplicate, FAISS near-duplicate, math, date, and AI error detection."""
    return run_error_detection(
        db=db,
        invoice_id=invoice_id,
        auto_extract_if_missing=auto_extract,
    )


@router.get("/{invoice_id}", response_model=VerificationResultResponse)
def fetch_verification_report(
    invoice_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """M3: Fetch the persisted verification and error detection report."""
    return get_verification_result(db=db, invoice_id=invoice_id)


@router.get("/{invoice_id}/report.pdf")
def download_verification_pdf(
    invoice_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """M3: Generate and download a ReportLab PDF audit report for the verified invoice."""
    pdf_path = generate_verification_pdf_report(db=db, invoice_id=invoice_id)
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=pdf_path.name,
    )
