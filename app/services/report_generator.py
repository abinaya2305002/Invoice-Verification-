"""ReportLab PDF Audit Report Generator for M3 Verification Results."""

from pathlib import Path
from xml.sax.saxutils import escape

from fastapi import HTTPException, status
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.models import ExtractedInvoiceData, Invoice, VerificationReport
from app.services.m1_collection import get_invoice_or_404
from app.services.m2_extraction import extraction_record_to_schema
from app.services.m3_error_detection import _to_verification_response


def generate_verification_pdf_report(db: Session, invoice_id: str) -> Path:
    """Generate (or regenerate) a ReportLab PDF audit report for an invoice."""
    invoice: Invoice = get_invoice_or_404(db, invoice_id)
    extraction = (
        db.query(ExtractedInvoiceData).filter(ExtractedInvoiceData.invoice_id == invoice_id).first()
    )
    report = (
        db.query(VerificationReport).filter(VerificationReport.invoice_id == invoice_id).first()
    )
    if not extraction or not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Invoice must complete M2 extraction and M3 verification before PDF export.",
        )

    extracted = extraction_record_to_schema(extraction)
    verification = _to_verification_response(report)

    report_dir = Path(settings.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = report_dir / f"verification_report_{invoice.id}.pdf"

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=8,
    )
    section_style = ParagraphStyle(
        "SectionTitle",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = styles["BodyText"]

    story = [
        Paragraph("Invoice Verification &amp; AI Audit Report", title_style),
        Paragraph(
            f"<b>Invoice ID:</b> {escape(invoice.id)} &nbsp;|&nbsp; "
            f"<b>File:</b> {escape(invoice.original_filename)}",
            body_style,
        ),
        Spacer(1, 10),
    ]

    status_color = {
        "APPROVED": "#15803D",
        "NEEDS_REVIEW": "#B45309",
        "REJECTED": "#B91C1C",
    }.get(verification.verification_status, "#334155")

    summary_rows = [
        ["Verification Status", verification.verification_status, "Risk Score", f"{verification.risk_score:.1f} / 100"],
        ["Vendor Name", extracted.vendor_name or "N/A", "Invoice Number", extracted.invoice_number or "N/A"],
        ["Invoice Date", extracted.invoice_date or "N/A", "Due Date", extracted.due_date or "N/A"],
        [
            "Subtotal / Tax",
            f"{extracted.currency} {extracted.subtotal or 0:.2f} / {extracted.tax_amount or 0:.2f}",
            "Total Amount",
            f"{extracted.currency} {extracted.total_amount or 0:.2f}",
        ],
    ]
    summary_table = Table(summary_rows, colWidths=[1.4 * inch, 2.2 * inch, 1.3 * inch, 2.2 * inch])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                ("TEXTCOLOR", (1, 0), (1, 0), colors.HexColor(status_color)),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(summary_table)

    story.append(Paragraph("AI Agent Audit Summary", section_style))
    story.append(Paragraph(escape(verification.ai_summary or "No summary available."), body_style))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(f"<b>Recommended Action:</b> {escape(verification.recommended_action)}", body_style)
    )

    story.append(Paragraph(f"Detected Flags &amp; Errors ({len(verification.flags)})", section_style))
    if verification.flags:
        flag_rows = [["Severity", "Code", "Category", "Details"]]
        for flag in verification.flags:
            flag_rows.append(
                [
                    flag.severity,
                    flag.code,
                    flag.category,
                    Paragraph(escape(flag.message), body_style),
                ]
            )
        flag_table = Table(flag_rows, colWidths=[0.9 * inch, 1.8 * inch, 1.0 * inch, 3.4 * inch])
        flag_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(flag_table)
    else:
        story.append(Paragraph("No mathematical, duplicate, or policy errors detected.", body_style))

    if extracted.line_items:
        story.append(Paragraph("Extracted Line Items", section_style))
        item_rows = [["Description", "Qty", "Unit Price", "Amount"]]
        for item in extracted.line_items:
            item_rows.append(
                [
                    Paragraph(escape(item.description), body_style),
                    f"{item.quantity:g}",
                    f"{item.unit_price:.2f}",
                    f"{item.amount:.2f}",
                ]
            )
        item_table = Table(item_rows, colWidths=[3.8 * inch, 0.8 * inch, 1.2 * inch, 1.3 * inch])
        item_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(item_table)

    if verification.similar_invoices:
        story.append(Paragraph("FAISS Similar Invoices", section_style))
        sim_rows = [["Invoice ID", "Vendor", "Invoice #", "Total", "Similarity"]]
        for sim in verification.similar_invoices[:5]:
            sim_rows.append(
                [
                    sim.invoice_id[:12] + "...",
                    sim.vendor_name or "N/A",
                    sim.invoice_number or "N/A",
                    f"{sim.total_amount:.2f}" if sim.total_amount is not None else "N/A",
                    f"{sim.similarity_score:.2%}",
                ]
            )
        sim_table = Table(sim_rows, colWidths=[1.5 * inch, 2.0 * inch, 1.4 * inch, 1.1 * inch, 1.1 * inch])
        sim_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#475569")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(sim_table)

    doc.build(story)
    report.report_pdf_path = str(pdf_path)
    db.commit()
    return pdf_path
