"""M2: Invoice Data Extraction Service.

Orchestrates PDF/image text extraction -> Llama 3 structured field extraction ->
canonical embedding generation -> FAISS vector indexing & persistence.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.core.models import ExtractedInvoiceData, Invoice
from app.schemas.extraction import (
    ExtractedInvoiceSchema,
    ExtractionResultResponse,
    LineItemSchema,
    SemanticSearchMatch,
    SemanticSearchResponse,
)
from app.services.embedding_faiss import faiss_store
from app.services.llm_agent import extract_invoice_fields_with_llama3
from app.services.m1_collection import get_invoice_or_404
from app.services.ocr_extractor import extract_raw_text


def build_canonical_text(extracted: ExtractedInvoiceSchema, raw_text: str) -> str:
    """Construct a normalized semantic string for FAISS embedding & similarity matching."""
    items_summary = "; ".join(
        f"{item.description} qty {item.quantity} price {item.unit_price} amount {item.amount}"
        for item in extracted.line_items
    )
    raw_snippet = raw_text[:300] if extracted.line_items else raw_text[:800]
    parts = [
        f"vendor {extracted.vendor_name or ''}",
        f"invoice {extracted.invoice_number or ''}",
        f"date {extracted.invoice_date or ''}",
        f"currency {extracted.currency}",
        f"total {extracted.total_amount if extracted.total_amount is not None else ''}",
        f"items {items_summary}",
        raw_snippet,
    ]
    return " | ".join(parts)


def run_invoice_extraction(
    db: Session,
    invoice_id: str,
    raw_text_override: str | None = None,
) -> ExtractionResultResponse:
    """Execute M2 extraction on a collected invoice and index its vector in FAISS."""
    invoice = get_invoice_or_404(db, invoice_id)

    raw_text, text_source = extract_raw_text(
        Path(invoice.storage_path),
        invoice.file_type,
        raw_text_override=raw_text_override,
    )

    extracted_schema, llm_method = extract_invoice_fields_with_llama3(raw_text)
    extraction_method = f"{text_source}+{llm_method}"
    canonical_text = build_canonical_text(extracted_schema, raw_text)

    vector_id = faiss_store.add_or_update(
        invoice_id=invoice.id,
        text=canonical_text,
        meta={
            "vendor_name": extracted_schema.vendor_name,
            "invoice_number": extracted_schema.invoice_number,
            "total_amount": extracted_schema.total_amount,
            "invoice_date": extracted_schema.invoice_date,
        },
    )

    line_items_json = json.dumps([item.model_dump() for item in extracted_schema.line_items])
    now = datetime.now(timezone.utc)

    record = db.query(ExtractedInvoiceData).filter(ExtractedInvoiceData.invoice_id == invoice.id).first()
    if record is None:
        record = ExtractedInvoiceData(invoice_id=invoice.id)
        db.add(record)

    record.raw_text = raw_text
    record.vendor_name = extracted_schema.vendor_name
    record.vendor_email = extracted_schema.vendor_email
    record.vendor_tax_id = extracted_schema.vendor_tax_id
    record.invoice_number = extracted_schema.invoice_number
    record.invoice_date = extracted_schema.invoice_date
    record.due_date = extracted_schema.due_date
    record.currency = extracted_schema.currency
    record.line_items_json = line_items_json
    record.subtotal = extracted_schema.subtotal
    record.tax_rate = extracted_schema.tax_rate
    record.tax_amount = extracted_schema.tax_amount
    record.discount_amount = extracted_schema.discount_amount
    record.total_amount = extracted_schema.total_amount
    record.payment_terms = extracted_schema.payment_terms
    record.extraction_method = extraction_method
    record.confidence_score = extracted_schema.confidence_score
    record.faiss_vector_id = vector_id
    record.canonical_text = canonical_text
    record.extracted_at = now

    invoice.status = "EXTRACTED"
    db.commit()
    db.refresh(record)
    db.refresh(invoice)

    return _to_extraction_response(invoice, record)


def get_extraction_result(db: Session, invoice_id: str) -> ExtractionResultResponse:
    """Return previously extracted M2 invoice data or raise 404."""
    invoice = get_invoice_or_404(db, invoice_id)
    record = db.query(ExtractedInvoiceData).filter(ExtractedInvoiceData.invoice_id == invoice.id).first()
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Invoice '{invoice_id}' has not been extracted yet. Run POST /api/v1/extraction/{invoice_id} first.",
        )
    return _to_extraction_response(invoice, record)


def search_invoices_semantic(query: str, top_k: int = 5) -> SemanticSearchResponse:
    """Search indexed invoices in FAISS using semantic text similarity."""
    raw_matches = faiss_store.search_similar(query_text=query, top_k=top_k)
    matches = [SemanticSearchMatch(**m) for m in raw_matches]
    return SemanticSearchResponse(
        query=query,
        total_indexed=faiss_store.total_vectors,
        matches=matches,
    )


def extraction_record_to_schema(record: ExtractedInvoiceData) -> ExtractedInvoiceSchema:
    """Convert ORM ExtractedInvoiceData into ExtractedInvoiceSchema."""
    raw_items = json.loads(record.line_items_json or "[]")
    items = [LineItemSchema.model_validate(item) for item in raw_items]
    return ExtractedInvoiceSchema(
        vendor_name=record.vendor_name,
        vendor_email=record.vendor_email,
        vendor_tax_id=record.vendor_tax_id,
        invoice_number=record.invoice_number,
        invoice_date=record.invoice_date,
        due_date=record.due_date,
        currency=record.currency,
        line_items=items,
        subtotal=record.subtotal,
        tax_rate=record.tax_rate,
        tax_amount=record.tax_amount,
        discount_amount=record.discount_amount,
        total_amount=record.total_amount,
        payment_terms=record.payment_terms,
        confidence_score=record.confidence_score,
    )


def _to_extraction_response(invoice: Invoice, record: ExtractedInvoiceData) -> ExtractionResultResponse:
    schema = extraction_record_to_schema(record)
    preview = record.raw_text[:400] + ("..." if len(record.raw_text) > 400 else "")
    return ExtractionResultResponse(
        invoice_id=invoice.id,
        status=invoice.status,
        extraction_method=record.extraction_method,
        faiss_vector_id=record.faiss_vector_id,
        raw_text_preview=preview,
        extracted_data=schema,
        extracted_at=record.extracted_at,
    )
