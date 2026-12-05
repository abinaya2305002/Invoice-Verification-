"""M1: Invoice Collection Service.

Handles PDF and image invoice ingestion, format validation, SHA-256 content
fingerprinting for exact duplicate detection, disk persistence, and DB metadata.
"""

import hashlib
import io
import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile, status
from PIL import Image, UnidentifiedImageError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.models import Invoice

ALLOWED_PDF_EXTENSIONS = {".pdf"}
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}
ALLOWED_EXTENSIONS = ALLOWED_PDF_EXTENSIONS | ALLOWED_IMAGE_EXTENSIONS
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB


def _validate_and_classify_file(filename: str, content: bytes) -> tuple[str, str]:
    """Validate file extension, size, and binary header; return (file_type, mime_type)."""
    if not filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Filename is required.")
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
        )

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    if ext in ALLOWED_PDF_EXTENSIONS:
        if not content.lstrip().startswith(b"%PDF"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid PDF file: missing %PDF header signature.",
            )
        return "pdf", "application/pdf"

    # Validate image integrity using Pillow
    try:
        with Image.open(io.BytesIO(content)) as img:
            img.verify()
            img_format = (img.format or ext.lstrip(".")).lower()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid or corrupted image file: {exc}",
        ) from exc

    mime_map = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "tiff": "image/tiff",
        "tif": "image/tiff",
        "bmp": "image/bmp",
        "webp": "image/webp",
    }
    return "image", mime_map.get(img_format, "image/png")


async def collect_invoice_file(
    db: Session,
    upload: UploadFile,
    user_id: str,
    source_channel: str = "web_upload",
) -> tuple[Invoice, bool]:
    """Validate, hash, store, and register an uploaded invoice file (PDF or image)."""
    content = await upload.read()
    original_filename = Path(upload.filename or "invoice").name
    file_type, mime_type = _validate_and_classify_file(original_filename, content)

    sha256_hash = hashlib.sha256(content).hexdigest()
    existing_match = (
        db.query(Invoice)
        .filter(Invoice.sha256_hash == sha256_hash)
        .order_by(Invoice.created_at.asc())
        .first()
    )

    ext = Path(original_filename).suffix.lower()
    invoice_id = str(uuid.uuid4())
    stored_filename = f"{invoice_id}{ext}"

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    storage_path = upload_dir / stored_filename
    storage_path.write_bytes(content)

    invoice = Invoice(
        id=invoice_id,
        original_filename=original_filename,
        stored_filename=stored_filename,
        file_type=file_type,
        mime_type=mime_type,
        file_size_bytes=len(content),
        sha256_hash=sha256_hash,
        storage_path=str(storage_path),
        source_channel=source_channel,
        exact_duplicate_of_id=existing_match.id if existing_match else None,
        status="COLLECTED",
        uploaded_by_id=user_id,
    )
    db.add(invoice)
    db.commit()
    db.refresh(invoice)

    return invoice, existing_match is not None


def get_invoice_or_404(db: Session, invoice_id: str) -> Invoice:
    """Fetch an invoice record or raise HTTP 404."""
    invoice = db.query(Invoice).filter(Invoice.id == invoice_id).first()
    if not invoice:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Invoice '{invoice_id}' not found.",
        )
    return invoice


def list_invoices(
    db: Session,
    status_filter: str | None = None,
    skip: int = 0,
    limit: int = 50,
) -> tuple[int, list[Invoice]]:
    """List invoices with optional lifecycle status filtering and pagination."""
    query = db.query(Invoice)
    if status_filter:
        query = query.filter(Invoice.status == status_filter.upper())
    total = query.count()
    items = query.order_by(Invoice.created_at.desc()).offset(skip).limit(limit).all()
    return total, items


def delete_invoice(db: Session, invoice_id: str) -> None:
    """Delete an invoice record, its stored file, and any FAISS vector entry."""
    from app.services.embedding_faiss import faiss_store

    invoice = get_invoice_or_404(db, invoice_id)
    file_path = Path(invoice.storage_path)
    if file_path.exists():
        file_path.unlink(missing_ok=True)
    faiss_store.remove(invoice_id)
    db.delete(invoice)
    db.commit()
