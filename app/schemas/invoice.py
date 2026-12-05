"""M1: Invoice Collection schemas."""

from datetime import datetime
from pydantic import BaseModel


class InvoiceRecord(BaseModel):
    id: str
    original_filename: str
    stored_filename: str
    file_type: str
    mime_type: str
    file_size_bytes: int
    sha256_hash: str
    source_channel: str
    exact_duplicate_of_id: str | None = None
    status: str
    uploaded_by_id: str
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class InvoiceUploadResponse(BaseModel):
    message: str
    invoice: InvoiceRecord
    is_exact_file_duplicate: bool = False


class BatchUploadResponse(BaseModel):
    total_uploaded: int
    duplicates_detected: int
    invoices: list[InvoiceUploadResponse]


class InvoiceListResponse(BaseModel):
    total: int
    items: list[InvoiceRecord]
