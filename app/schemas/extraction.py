"""M2: Invoice Data Extraction & FAISS Vector Search schemas."""

from datetime import datetime
from pydantic import BaseModel, Field


class LineItemSchema(BaseModel):
    description: str = ""
    quantity: float = 1.0
    unit_price: float = 0.0
    amount: float = 0.0


class ExtractedInvoiceSchema(BaseModel):
    vendor_name: str | None = None
    vendor_email: str | None = None
    vendor_tax_id: str | None = None
    invoice_number: str | None = None
    invoice_date: str | None = None
    due_date: str | None = None
    currency: str = "USD"
    line_items: list[LineItemSchema] = Field(default_factory=list)
    subtotal: float | None = None
    tax_rate: float | None = None
    tax_amount: float | None = None
    discount_amount: float = 0.0
    total_amount: float | None = None
    payment_terms: str | None = None
    confidence_score: float = 0.0


class ExtractionRequest(BaseModel):
    raw_text_override: str | None = Field(
        default=None,
        description="Optional pre-OCR text (useful for scanned images when local Tesseract is unavailable).",
    )


class ExtractionResultResponse(BaseModel):
    invoice_id: str
    status: str
    extraction_method: str
    faiss_vector_id: int | None = None
    raw_text_preview: str
    extracted_data: ExtractedInvoiceSchema
    extracted_at: datetime


class SemanticSearchMatch(BaseModel):
    invoice_id: str
    similarity_score: float
    vendor_name: str | None = None
    invoice_number: str | None = None
    total_amount: float | None = None
    invoice_date: str | None = None


class SemanticSearchResponse(BaseModel):
    query: str
    total_indexed: int
    matches: list[SemanticSearchMatch]
