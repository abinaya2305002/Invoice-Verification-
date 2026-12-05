"""Llama 3 AI Agent Service for structured invoice extraction (M2) and audit reasoning (M3).

Supports:
1. Groq API (Llama 3 / llama-3.3-70b-versatile) when GROQ_API_KEY is configured
2. Local Ollama (llama3) when running at OLLAMA_BASE_URL
3. Deterministic NLP/Regex + Rule-Synthesis fallback when no LLM endpoint is active,
   ensuring reliable offline execution and interview demos without external keys.
"""

import json
import re
from typing import Any

import httpx

from app.core.config import settings
from app.schemas.extraction import ExtractedInvoiceSchema, LineItemSchema

EXTRACTION_SYSTEM_PROMPT = """You are an expert finance AI agent specializing in invoice data extraction.
Extract structured JSON matching this exact schema from the raw invoice text:
{
  "vendor_name": string | null,
  "vendor_email": string | null,
  "vendor_tax_id": string | null,
  "invoice_number": string | null,
  "invoice_date": "YYYY-MM-DD" | null,
  "due_date": "YYYY-MM-DD" | null,
  "currency": "USD" | string,
  "line_items": [{"description": string, "quantity": number, "unit_price": number, "amount": number}],
  "subtotal": number | null,
  "tax_rate": number | null,
  "tax_amount": number | null,
  "discount_amount": number,
  "total_amount": number | null,
  "payment_terms": string | null,
  "confidence_score": number
}
Return ONLY valid JSON with no markdown fences or commentary."""

AUDIT_SYSTEM_PROMPT = """You are a senior finance audit AI agent.
Given extracted invoice fields, deterministic validation flags, and FAISS similar invoice matches,
write a concise 2-4 sentence audit summary explaining the verification decision and key risks.
Return plain text only."""


def _clean_json_text(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _call_groq_chat(system_prompt: str, user_prompt: str) -> str | None:
    if not settings.groq_api_key:
        return None
    try:
        from groq import Groq

        client = Groq(api_key=settings.groq_api_key, timeout=20.0)
        completion = client.chat.completions.create(
            model=settings.groq_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        return completion.choices[0].message.content
    except Exception:
        return None


def _call_ollama_chat(system_prompt: str, user_prompt: str) -> str | None:
    try:
        resp = httpx.post(
            f"{settings.ollama_base_url.rstrip('/')}/api/chat",
            json={
                "model": settings.ollama_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=8.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            return data.get("message", {}).get("content")
    except Exception:
        return None
    return None


def _invoke_llama3(system_prompt: str, user_prompt: str) -> tuple[str | None, str]:
    """Invoke Llama 3 according to configured provider order."""
    provider = settings.llm_provider.lower().strip()
    if provider == "fallback":
        return None, "rule_fallback"

    if provider in ("auto", "groq"):
        groq_out = _call_groq_chat(system_prompt, user_prompt)
        if groq_out:
            return groq_out, f"llama3_groq:{settings.groq_model}"

    if provider in ("auto", "ollama"):
        ollama_out = _call_ollama_chat(system_prompt, user_prompt)
        if ollama_out:
            return ollama_out, f"llama3_ollama:{settings.ollama_model}"

    return None, "rule_fallback"


def _parse_float(value: str | None) -> float | None:
    if not value:
        return None
    cleaned = re.sub(r"[^0-9.\-]", "", value.replace(",", ""))
    if not cleaned or cleaned in ("-", "."):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _fallback_extract_invoice(raw_text: str) -> ExtractedInvoiceSchema:
    """Deterministic regex/NLP invoice parser used when Llama 3 API/Ollama is offline."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

    # Vendor name: explicit label or first non-generic header line
    vendor_name = None
    vendor_match = re.search(r"(?:Vendor|From|Supplier|Bill\s*From)\s*[:\-]\s*(.+)", raw_text, re.I)
    if vendor_match:
        vendor_name = vendor_match.group(1).strip()
    elif lines:
        for line in lines[:4]:
            if not re.match(r"^(INVOICE|TAX INVOICE|BILL|RECEIPT)\b", line, re.I):
                vendor_name = line
                break

    email_match = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", raw_text)
    tax_id_match = re.search(r"(?:Tax\s*ID|GSTIN|VAT|EIN)\s*[:#\-]?\s*([A-Z0-9\-]{5,})", raw_text, re.I)
    inv_num_match = re.search(
        r"(?:Invoice\s*(?:No\.?|Number|#)|Inv\s*#)\s*[:#\-]?\s*([A-Z0-9\-/]+)", raw_text, re.I
    )
    inv_date_match = re.search(
        r"(?:Invoice\s*Date|(?<!Due\s)(?<!Payment\s)\bDate)\s*[:\-]?\s*(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})",
        raw_text,
        re.I,
    )
    due_date_match = re.search(
        r"(?:Due\s*Date|Payment\s*Due)\s*[:\-]?\s*(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})",
        raw_text,
        re.I,
    )
    terms_match = re.search(r"(?:Payment\s*Terms|Terms)\s*[:\-]\s*(.+)", raw_text, re.I)

    currency = "USD"
    if "EUR" in raw_text or "€" in raw_text:
        currency = "EUR"
    elif "INR" in raw_text or "₹" in raw_text:
        currency = "INR"
    elif "GBP" in raw_text or "£" in raw_text:
        currency = "GBP"

    # Line items pattern: "<desc> | qty | unit_price | amount" or "<desc> <qty> x <unit_price> = <amount>"
    line_items: list[LineItemSchema] = []
    pipe_pattern = re.compile(
        r"^(?P<desc>[A-Za-z0-9 ,.&()/_\-]+?)\s*\|\s*(?P<qty>\d+(?:\.\d+)?)\s*\|\s*\$?(?P<price>\d+(?:,\d{3})*(?:\.\d+)?)\s*\|\s*\$?(?P<amt>\d+(?:,\d{3})*(?:\.\d+)?)$"
    )
    x_pattern = re.compile(
        r"^(?P<desc>[A-Za-z0-9 ,.&()/_\-]+?)\s+(?P<qty>\d+(?:\.\d+)?)\s*[xX*]\s*\$?(?P<price>\d+(?:,\d{3})*(?:\.\d+)?)\s*=?\s*\$?(?P<amt>\d+(?:,\d{3})*(?:\.\d+)?)$"
    )
    for line in lines:
        m = pipe_pattern.match(line) or x_pattern.match(line)
        if m:
            line_items.append(
                LineItemSchema(
                    description=m.group("desc").strip(),
                    quantity=float(m.group("qty")),
                    unit_price=float(m.group("price").replace(",", "")),
                    amount=float(m.group("amt").replace(",", "")),
                )
            )

    subtotal_match = re.search(
        r"(?<![A-Za-z])Sub\s*-?\s*total\s*[:\-]?\s*\$?\s*([0-9,]+\.\d{1,2}|[0-9,]+)",
        raw_text,
        re.I,
    )
    tax_match = re.search(
        r"(?<![A-Za-z])Tax(?:\s*\((\d+(?:\.\d+)?)%\))?\s*[:\-]?\s*\$?\s*([0-9,]+\.\d{1,2}|[0-9,]+)",
        raw_text,
        re.I,
    )
    discount_match = re.search(
        r"(?<![A-Za-z])Discount\s*[:\-]?\s*\$?\s*([0-9,]+\.\d{1,2}|[0-9,]+)",
        raw_text,
        re.I,
    )
    total_match = re.search(
        r"(?<![A-Za-z])(?:Grand\s*Total|Total\s*Amount|Total\s*Due|Total)\s*[:\-]?\s*\$?\s*(-?[0-9,]+\.\d{1,2}|-?[0-9,]+)",
        raw_text,
        re.I,
    )

    subtotal = _parse_float(subtotal_match.group(1)) if subtotal_match else None
    tax_rate = float(tax_match.group(1)) if (tax_match and tax_match.group(1)) else None
    tax_amount = _parse_float(tax_match.group(2)) if tax_match else None
    discount_amount = _parse_float(discount_match.group(1)) if discount_match else 0.0
    total_amount = _parse_float(total_match.group(1)) if total_match else None

    populated = sum(
        1
        for val in (vendor_name, inv_num_match, inv_date_match, total_amount)
        if val is not None
    )
    confidence = round(0.45 + 0.12 * populated + (0.07 if line_items else 0.0), 2)

    return ExtractedInvoiceSchema(
        vendor_name=vendor_name,
        vendor_email=email_match.group(0) if email_match else None,
        vendor_tax_id=tax_id_match.group(1) if tax_id_match else None,
        invoice_number=inv_num_match.group(1) if inv_num_match else None,
        invoice_date=inv_date_match.group(1) if inv_date_match else None,
        due_date=due_date_match.group(1) if due_date_match else None,
        currency=currency,
        line_items=line_items,
        subtotal=subtotal,
        tax_rate=tax_rate,
        tax_amount=tax_amount,
        discount_amount=discount_amount or 0.0,
        total_amount=total_amount,
        payment_terms=terms_match.group(1).strip() if terms_match else None,
        confidence_score=min(0.98, confidence),
    )


def extract_invoice_fields_with_llama3(raw_text: str) -> tuple[ExtractedInvoiceSchema, str]:
    """Use Llama 3 AI Agent (with deterministic fallback) to extract structured invoice data."""
    if not raw_text.strip():
        return ExtractedInvoiceSchema(confidence_score=0.0), "empty_text"

    llm_output, method = _invoke_llama3(
        EXTRACTION_SYSTEM_PROMPT,
        f"Extract structured invoice JSON from this document:\n\n{raw_text[:8000]}",
    )
    if llm_output:
        try:
            parsed = json.loads(_clean_json_text(llm_output))
            schema = ExtractedInvoiceSchema.model_validate(parsed)
            return schema, method
        except Exception:
            pass

    return _fallback_extract_invoice(raw_text), "llama3_rule_fallback"


def summarize_verification_with_llama3(
    extracted: ExtractedInvoiceSchema,
    flags: list[dict[str, Any]],
    similar_matches: list[dict[str, Any]],
    verification_status: str,
    risk_score: float,
) -> tuple[str, str]:
    """Generate an AI audit summary and recommended action using Llama 3 or deterministic fallback."""
    context_payload = {
        "vendor_name": extracted.vendor_name,
        "invoice_number": extracted.invoice_number,
        "total_amount": extracted.total_amount,
        "verification_status": verification_status,
        "risk_score": risk_score,
        "flags": flags,
        "similar_invoices": similar_matches[:3],
    }

    llm_summary, _ = _invoke_llama3(
        AUDIT_SYSTEM_PROMPT,
        f"Summarize this invoice verification result:\n{json.dumps(context_payload, indent=2)}",
    )
    if llm_summary and llm_summary.strip():
        action = _recommended_action_for(verification_status, flags)
        return llm_summary.strip(), action

    # Deterministic professional audit summary
    inv_label = extracted.invoice_number or "Unknown Invoice"
    vendor_label = extracted.vendor_name or "Unknown Vendor"
    if not flags:
        summary = (
            f"Invoice {inv_label} from {vendor_label} (Total: {extracted.currency} "
            f"{extracted.total_amount or 0:.2f}) passed all duplicate, mathematical, "
            f"and completeness checks with a risk score of {risk_score:.1f}/100."
        )
    else:
        top_issues = "; ".join(f"[{f['severity']}] {f['message']}" for f in flags[:3])
        summary = (
            f"Invoice {inv_label} from {vendor_label} was marked {verification_status} "
            f"(Risk Score: {risk_score:.1f}/100) with {len(flags)} flag(s): {top_issues}."
        )
    return summary, _recommended_action_for(verification_status, flags)


def _recommended_action_for(verification_status: str, flags: list[dict[str, Any]]) -> str:
    if verification_status == "REJECTED":
        if any(f["category"] == "DUPLICATE" for f in flags):
            return "Block payment immediately and verify potential duplicate submission with vendor."
        return "Reject invoice and request corrected document from vendor."
    if verification_status == "NEEDS_REVIEW":
        return "Route to finance reviewer to verify flagged discrepancies before payment approval."
    return "Auto-approve invoice for accounts payable scheduling."
