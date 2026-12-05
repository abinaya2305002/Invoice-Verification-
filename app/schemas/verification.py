"""M3: Error Detection & Verification Report schemas."""

from datetime import datetime
from pydantic import BaseModel, Field


class ErrorFlag(BaseModel):
    code: str
    severity: str  # CRITICAL | HIGH | MEDIUM | LOW | INFO
    category: str  # DUPLICATE | MATH | COMPLETENESS | DATE | POLICY
    message: str
    field: str | None = None
    expected_value: str | None = None
    actual_value: str | None = None


class SimilarInvoiceMatch(BaseModel):
    invoice_id: str
    similarity_score: float
    vendor_name: str | None = None
    invoice_number: str | None = None
    total_amount: float | None = None
    invoice_date: str | None = None


class VerificationResultResponse(BaseModel):
    report_id: str
    invoice_id: str
    verification_status: str  # APPROVED | NEEDS_REVIEW | REJECTED
    is_duplicate: bool
    has_errors: bool
    risk_score: float = Field(..., ge=0.0, le=100.0)
    flags: list[ErrorFlag] = Field(default_factory=list)
    similar_invoices: list[SimilarInvoiceMatch] = Field(default_factory=list)
    ai_summary: str
    recommended_action: str
    pdf_report_url: str
    verified_at: datetime
