"""M3: Error Detection & Verification Service.

Performs multi-layer automated invoice verification:
1. Exact duplicate detection (SHA-256 hash + normalized vendor & invoice number)
2. Semantic near-duplicate detection via FAISS vector similarity search
3. Mathematical validation (line items, subtotal, tax calculation, grand total)
4. Completeness, date chronology, and financial policy checks
5. Llama 3 AI Agent audit summary & risk scoring
"""

import json
from datetime import date, datetime, timedelta, timezone

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.models import ExtractedInvoiceData, Invoice, VerificationReport
from app.schemas.verification import ErrorFlag, SimilarInvoiceMatch, VerificationResultResponse
from app.services.embedding_faiss import faiss_store
from app.services.llm_agent import summarize_verification_with_llama3
from app.services.m1_collection import get_invoice_or_404
from app.services.m2_extraction import extraction_record_to_schema, run_invoice_extraction

SEVERITY_WEIGHTS = {
    "CRITICAL": 45.0,
    "HIGH": 25.0,
    "MEDIUM": 15.0,
    "LOW": 5.0,
    "INFO": 0.0,
}


def _normalize_key(value: str | None) -> str:
    if not value:
        return ""
    return "".join(ch.lower() for ch in value if ch.isalnum())


def _parse_date(date_str: str | None) -> date | None:
    if not date_str:
        return None
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(date_str.strip(), fmt).date()
        except ValueError:
            continue
    return None


def run_error_detection(
    db: Session,
    invoice_id: str,
    auto_extract_if_missing: bool = True,
) -> VerificationResultResponse:
    """Run M3 verification checks on an invoice and persist the VerificationReport."""
    invoice = get_invoice_or_404(db, invoice_id)

    extraction = (
        db.query(ExtractedInvoiceData).filter(ExtractedInvoiceData.invoice_id == invoice.id).first()
    )
    if extraction is None:
        if not auto_extract_if_missing:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invoice must be extracted (M2) before running error detection (M3).",
            )
        run_invoice_extraction(db, invoice.id)
        db.refresh(invoice)
        extraction = (
            db.query(ExtractedInvoiceData)
            .filter(ExtractedInvoiceData.invoice_id == invoice.id)
            .first()
        )

    assert extraction is not None
    extracted_schema = extraction_record_to_schema(extraction)
    flags: list[ErrorFlag] = []

    # 1. Exact File Hash Duplicate Check (M1 fingerprint)
    if invoice.exact_duplicate_of_id:
        flags.append(
            ErrorFlag(
                code="EXACT_FILE_DUPLICATE",
                severity="CRITICAL",
                category="DUPLICATE",
                message=f"Exact file binary duplicate of invoice '{invoice.exact_duplicate_of_id}'.",
                field="sha256_hash",
                actual_value=invoice.sha256_hash[:16] + "...",
            )
        )

    # 2. Exact Business Key Duplicate Check: (vendor_name, invoice_number)
    norm_vendor = _normalize_key(extracted_schema.vendor_name)
    norm_inv_num = _normalize_key(extracted_schema.invoice_number)
    if norm_vendor and norm_inv_num:
        other_extractions = (
            db.query(ExtractedInvoiceData)
            .filter(ExtractedInvoiceData.invoice_id != invoice.id)
            .all()
        )
        for other in other_extractions:
            if (
                _normalize_key(other.vendor_name) == norm_vendor
                and _normalize_key(other.invoice_number) == norm_inv_num
            ):
                flags.append(
                    ErrorFlag(
                        code="DUPLICATE_INVOICE_NUMBER",
                        severity="CRITICAL",
                        category="DUPLICATE",
                        message=(
                            f"Duplicate invoice number '{extracted_schema.invoice_number}' "
                            f"for vendor '{extracted_schema.vendor_name}' "
                            f"(matches invoice '{other.invoice_id}')."
                        ),
                        field="invoice_number",
                        actual_value=extracted_schema.invoice_number,
                    )
                )
                break

    # 3. FAISS Semantic Near-Duplicate Detection
    similar_raw = faiss_store.search_similar(
        query_text=extraction.canonical_text,
        top_k=5,
        exclude_invoice_id=invoice.id,
    )
    similar_matches = [SimilarInvoiceMatch(**m) for m in similar_raw]
    already_flagged_exact = any(f.category == "DUPLICATE" for f in flags)

    if not already_flagged_exact:
        for match in similar_matches:
            if match.similarity_score >= settings.faiss_similarity_threshold:
                same_amount = (
                    extracted_schema.total_amount is not None
                    and match.total_amount is not None
                    and abs(extracted_schema.total_amount - match.total_amount)
                    <= max(1.0, 0.02 * abs(extracted_schema.total_amount))
                )
                severity = "HIGH" if same_amount else "MEDIUM"
                flags.append(
                    ErrorFlag(
                        code="SEMANTIC_NEAR_DUPLICATE",
                        severity=severity,
                        category="DUPLICATE",
                        message=(
                            f"FAISS detected high semantic similarity ({match.similarity_score:.2%}) "
                            f"with invoice '{match.invoice_id}' "
                            f"({match.vendor_name or 'Unknown'} / {match.invoice_number or 'N/A'})."
                        ),
                        field="faiss_similarity",
                        actual_value=f"{match.similarity_score:.4f}",
                    )
                )
                break

    # 4. Mathematical & Line-Item Checks
    tol = settings.math_tolerance
    line_sum = 0.0
    for idx, item in enumerate(extracted_schema.line_items, start=1):
        expected_amt = round(item.quantity * item.unit_price, 2)
        line_sum += item.amount
        if item.quantity < 0 or item.unit_price < 0 or item.amount < 0:
            flags.append(
                ErrorFlag(
                    code="NEGATIVE_LINE_ITEM",
                    severity="HIGH",
                    category="MATH",
                    message=f"Line item #{idx} ('{item.description}') contains negative quantity or price.",
                    field=f"line_items[{idx - 1}]",
                )
            )
        elif abs(expected_amt - item.amount) > tol:
            flags.append(
                ErrorFlag(
                    code="LINE_ITEM_MATH_ERROR",
                    severity="HIGH",
                    category="MATH",
                    message=(
                        f"Line item #{idx} ('{item.description}') math mismatch: "
                        f"{item.quantity} x {item.unit_price:.2f} = {expected_amt:.2f}, "
                        f"but billed {item.amount:.2f}."
                    ),
                    field=f"line_items[{idx - 1}].amount",
                    expected_value=f"{expected_amt:.2f}",
                    actual_value=f"{item.amount:.2f}",
                )
            )

    if extracted_schema.line_items and extracted_schema.subtotal is not None:
        if abs(round(line_sum, 2) - extracted_schema.subtotal) > tol:
            flags.append(
                ErrorFlag(
                    code="SUBTOTAL_MISMATCH",
                    severity="HIGH",
                    category="MATH",
                    message=(
                        f"Subtotal {extracted_schema.subtotal:.2f} does not match sum of "
                        f"line items ({line_sum:.2f})."
                    ),
                    field="subtotal",
                    expected_value=f"{line_sum:.2f}",
                    actual_value=f"{extracted_schema.subtotal:.2f}",
                )
            )

    if (
        extracted_schema.subtotal is not None
        and extracted_schema.tax_rate is not None
        and extracted_schema.tax_amount is not None
    ):
        expected_tax = round(extracted_schema.subtotal * (extracted_schema.tax_rate / 100.0), 2)
        if abs(expected_tax - extracted_schema.tax_amount) > max(0.05, tol):
            flags.append(
                ErrorFlag(
                    code="TAX_CALCULATION_ERROR",
                    severity="HIGH",
                    category="MATH",
                    message=(
                        f"Tax calculation mismatch: {extracted_schema.tax_rate}% of "
                        f"{extracted_schema.subtotal:.2f} is {expected_tax:.2f}, "
                        f"but invoice states {extracted_schema.tax_amount:.2f}."
                    ),
                    field="tax_amount",
                    expected_value=f"{expected_tax:.2f}",
                    actual_value=f"{extracted_schema.tax_amount:.2f}",
                )
            )

    if extracted_schema.subtotal is not None and extracted_schema.total_amount is not None:
        tax_val = extracted_schema.tax_amount or 0.0
        discount_val = extracted_schema.discount_amount or 0.0
        expected_total = round(extracted_schema.subtotal + tax_val - discount_val, 2)
        if abs(expected_total - extracted_schema.total_amount) > tol:
            flags.append(
                ErrorFlag(
                    code="TOTAL_MISMATCH",
                    severity="CRITICAL",
                    category="MATH",
                    message=(
                        f"Grand total mismatch: subtotal ({extracted_schema.subtotal:.2f}) + "
                        f"tax ({tax_val:.2f}) - discount ({discount_val:.2f}) = {expected_total:.2f}, "
                        f"but total_amount is {extracted_schema.total_amount:.2f}."
                    ),
                    field="total_amount",
                    expected_value=f"{expected_total:.2f}",
                    actual_value=f"{extracted_schema.total_amount:.2f}",
                )
            )

    # 5. Completeness, Date & Policy Checks
    required_checks = [
        ("vendor_name", extracted_schema.vendor_name),
        ("invoice_number", extracted_schema.invoice_number),
        ("invoice_date", extracted_schema.invoice_date),
        ("total_amount", extracted_schema.total_amount),
    ]
    for field_name, field_val in required_checks:
        if field_val is None or (isinstance(field_val, str) and not field_val.strip()):
            flags.append(
                ErrorFlag(
                    code="MISSING_REQUIRED_FIELD",
                    severity="HIGH",
                    category="COMPLETENESS",
                    message=f"Required invoice field '{field_name}' could not be extracted.",
                    field=field_name,
                )
            )

    if extracted_schema.total_amount is not None and extracted_schema.total_amount <= 0:
        flags.append(
            ErrorFlag(
                code="INVALID_TOTAL_AMOUNT",
                severity="CRITICAL",
                category="POLICY",
                message=f"Total amount must be positive; found {extracted_schema.total_amount:.2f}.",
                field="total_amount",
                actual_value=f"{extracted_schema.total_amount:.2f}",
            )
        )

    inv_dt = _parse_date(extracted_schema.invoice_date)
    due_dt = _parse_date(extracted_schema.due_date)
    today = datetime.now(timezone.utc).date()

    if inv_dt and inv_dt > today + timedelta(days=1):
        flags.append(
            ErrorFlag(
                code="FUTURE_INVOICE_DATE",
                severity="MEDIUM",
                category="DATE",
                message=f"Invoice date {inv_dt.isoformat()} is in the future.",
                field="invoice_date",
                actual_value=inv_dt.isoformat(),
            )
        )
    if inv_dt and due_dt and due_dt < inv_dt:
        flags.append(
            ErrorFlag(
                code="INVALID_DATE_ORDER",
                severity="MEDIUM",
                category="DATE",
                message=f"Due date {due_dt.isoformat()} precedes invoice date {inv_dt.isoformat()}.",
                field="due_date",
                actual_value=due_dt.isoformat(),
            )
        )

    if (
        extracted_schema.total_amount is not None
        and extracted_schema.total_amount >= settings.high_value_threshold
    ):
        flags.append(
            ErrorFlag(
                code="HIGH_VALUE_APPROVAL_REQUIRED",
                severity="LOW",
                category="POLICY",
                message=(
                    f"Invoice total ({extracted_schema.currency} {extracted_schema.total_amount:.2f}) "
                    f"exceeds high-value threshold ({settings.high_value_threshold:.2f})."
                ),
                field="total_amount",
                actual_value=f"{extracted_schema.total_amount:.2f}",
            )
        )

    # Risk scoring & final status decision
    raw_risk = sum(SEVERITY_WEIGHTS.get(flag.severity, 10.0) for flag in flags)
    risk_score = round(min(100.0, raw_risk), 1)
    is_duplicate = any(f.category == "DUPLICATE" for f in flags)
    has_errors = any(f.severity in ("CRITICAL", "HIGH", "MEDIUM") for f in flags)

    if any(f.severity == "CRITICAL" for f in flags) or risk_score >= 60.0:
        verification_status = "REJECTED"
    elif has_errors or risk_score >= 15.0:
        verification_status = "NEEDS_REVIEW"
    else:
        verification_status = "APPROVED"

    flags_dicts = [f.model_dump() for f in flags]
    similar_dicts = [m.model_dump() for m in similar_matches]

    ai_summary, recommended_action = summarize_verification_with_llama3(
        extracted=extracted_schema,
        flags=flags_dicts,
        similar_matches=similar_dicts,
        verification_status=verification_status,
        risk_score=risk_score,
    )

    now = datetime.now(timezone.utc)
    report = db.query(VerificationReport).filter(VerificationReport.invoice_id == invoice.id).first()
    if report is None:
        report = VerificationReport(invoice_id=invoice.id)
        db.add(report)

    report.verification_status = verification_status
    report.is_duplicate = is_duplicate
    report.has_errors = has_errors
    report.risk_score = risk_score
    report.flags_json = json.dumps(flags_dicts)
    report.similar_invoices_json = json.dumps(similar_dicts)
    report.ai_summary = ai_summary
    report.recommended_action = recommended_action
    report.verified_at = now

    invoice.status = "VERIFIED" if verification_status == "APPROVED" else "FLAGGED"
    db.commit()
    db.refresh(report)
    db.refresh(invoice)

    return _to_verification_response(report)


def get_verification_result(db: Session, invoice_id: str) -> VerificationResultResponse:
    """Fetch existing M3 VerificationReport for an invoice or raise 404."""
    get_invoice_or_404(db, invoice_id)
    report = db.query(VerificationReport).filter(VerificationReport.invoice_id == invoice_id).first()
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Verification report for invoice '{invoice_id}' not found. Run POST /api/v1/verification/{invoice_id} first.",
        )
    return _to_verification_response(report)


def _to_verification_response(report: VerificationReport) -> VerificationResultResponse:
    flags = [ErrorFlag.model_validate(item) for item in json.loads(report.flags_json or "[]")]
    similar = [
        SimilarInvoiceMatch.model_validate(item)
        for item in json.loads(report.similar_invoices_json or "[]")
    ]
    return VerificationResultResponse(
        report_id=report.id,
        invoice_id=report.invoice_id,
        verification_status=report.verification_status,
        is_duplicate=report.is_duplicate,
        has_errors=report.has_errors,
        risk_score=report.risk_score,
        flags=flags,
        similar_invoices=similar,
        ai_summary=report.ai_summary,
        recommended_action=report.recommended_action,
        pdf_report_url=f"/api/v1/verification/{report.invoice_id}/report.pdf",
        verified_at=report.verified_at,
    )
