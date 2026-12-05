"""SQLAlchemy ORM models for Users, M1 Invoices, M2 Extractions, and M3 Verification Reports."""

import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid_str() -> str:
    return str(uuid.uuid4())


class User(Base):
    """Finance staff / API user authenticated via JWT."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    username: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False)
    email: Mapped[str] = mapped_column(String(160), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(160), default="", nullable=False)
    role: Mapped[str] = mapped_column(String(40), default="finance_analyst", nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(256), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    invoices: Mapped[list["Invoice"]] = relationship("Invoice", back_populates="owner")


class Invoice(Base):
    """M1 Invoice Collection record storing uploaded PDF/image metadata and hash."""

    __tablename__ = "invoices"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(20), nullable=False)  # pdf | image
    mime_type: Mapped[str] = mapped_column(String(100), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    storage_path: Mapped[str] = mapped_column(String(500), nullable=False)
    source_channel: Mapped[str] = mapped_column(String(60), default="web_upload", nullable=False)
    exact_duplicate_of_id: Mapped[str | None] = mapped_column(String(36), nullable=True)

    # Lifecycle status: COLLECTED -> EXTRACTED -> VERIFIED / FLAGGED / FAILED
    status: Mapped[str] = mapped_column(String(40), default="COLLECTED", index=True, nullable=False)
    uploaded_by_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    owner: Mapped["User"] = relationship("User", back_populates="invoices")
    extraction: Mapped["ExtractedInvoiceData | None"] = relationship(
        "ExtractedInvoiceData", back_populates="invoice", uselist=False, cascade="all, delete-orphan"
    )
    verification: Mapped["VerificationReport | None"] = relationship(
        "VerificationReport", back_populates="invoice", uselist=False, cascade="all, delete-orphan"
    )


class ExtractedInvoiceData(Base):
    """M2 Extracted structured invoice fields, raw OCR/PDF text, and FAISS vector ID."""

    __tablename__ = "extracted_invoice_data"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    invoice_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("invoices.id", ondelete="CASCADE"), unique=True, nullable=False
    )

    raw_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    vendor_name: Mapped[str | None] = mapped_column(String(200), index=True, nullable=True)
    vendor_email: Mapped[str | None] = mapped_column(String(200), nullable=True)
    vendor_tax_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    invoice_number: Mapped[str | None] = mapped_column(String(120), index=True, nullable=True)
    invoice_date: Mapped[str | None] = mapped_column(String(40), nullable=True)
    due_date: Mapped[str | None] = mapped_column(String(40), nullable=True)
    currency: Mapped[str] = mapped_column(String(16), default="USD", nullable=False)

    line_items_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    subtotal: Mapped[float | None] = mapped_column(Float, nullable=True)
    tax_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    tax_amount: Mapped[float | None] = mapped_column(Float, nullable=True)
    discount_amount: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    total_amount: Mapped[float | None] = mapped_column(Float, nullable=True)
    payment_terms: Mapped[str | None] = mapped_column(String(200), nullable=True)

    extraction_method: Mapped[str] = mapped_column(String(80), default="llama3", nullable=False)
    confidence_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    faiss_vector_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    canonical_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    extracted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    invoice: Mapped["Invoice"] = relationship("Invoice", back_populates="extraction")


class VerificationReport(Base):
    """M3 Error Detection & AI Verification Report."""

    __tablename__ = "verification_reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    invoice_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("invoices.id", ondelete="CASCADE"), unique=True, nullable=False
    )

    verification_status: Mapped[str] = mapped_column(
        String(40), default="NEEDS_REVIEW", index=True, nullable=False
    )  # APPROVED | NEEDS_REVIEW | REJECTED
    is_duplicate: Mapped[bool] = mapped_column(default=False, nullable=False)
    has_errors: Mapped[bool] = mapped_column(default=False, nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)  # 0-100

    flags_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    similar_invoices_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    ai_summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    recommended_action: Mapped[str] = mapped_column(String(200), default="", nullable=False)
    report_pdf_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    verified_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    invoice: Mapped["Invoice"] = relationship("Invoice", back_populates="verification")
