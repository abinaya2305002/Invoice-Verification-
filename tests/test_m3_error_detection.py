"""Tests for M3: Error Detection, FAISS Near-Duplicate Detection, and ReportLab PDF export."""

from fastapi.testclient import TestClient


def test_clean_invoice_approved_and_pdf_report_generated(
    test_client: TestClient, auth_headers: dict[str, str], pdf_factory
):
    pdf_bytes = pdf_factory(
        [
            "Vendor: Apex Logistics Inc",
            "Invoice Number: APX-9001",
            "Invoice Date: 2026-11-15",
            "Due Date: 2026-12-15",
            "Freight Delivery | 3 | 200.00 | 600.00",
            "Subtotal: $600.00",
            "Tax (10%): $60.00",
            "Total Amount: $660.00",
        ]
    )
    up = test_client.post(
        "/api/v1/invoices/upload",
        headers=auth_headers,
        files={"file": ("apex_9001.pdf", pdf_bytes, "application/pdf")},
    )
    invoice_id = up.json()["invoice"]["id"]

    # Run M3 directly with auto_extract=true
    ver = test_client.post(f"/api/v1/verification/{invoice_id}", headers=auth_headers)
    assert ver.status_code == 200
    v_data = ver.json()
    assert v_data["verification_status"] == "APPROVED"
    assert v_data["is_duplicate"] is False
    assert v_data["has_errors"] is False
    assert v_data["risk_score"] == 0.0
    assert v_data["flags"] == []

    # Download ReportLab PDF audit report
    pdf_resp = test_client.get(
        f"/api/v1/verification/{invoice_id}/report.pdf", headers=auth_headers
    )
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF")


def test_math_tax_and_date_errors_detected(
    test_client: TestClient, auth_headers: dict[str, str], pdf_factory
):
    bad_pdf = pdf_factory(
        [
            "Vendor: Broken Billing LLC",
            "Invoice Number: BB-404",
            "Invoice Date: 2026-11-20",
            "Due Date: 2026-11-01",
            "Consulting Hours | 2 | 100.00 | 250.00",
            "Subtotal: $250.00",
            "Tax (10%): $50.00",
            "Total Amount: $400.00",
        ]
    )
    up = test_client.post(
        "/api/v1/invoices/upload",
        headers=auth_headers,
        files={"file": ("broken_404.pdf", bad_pdf, "application/pdf")},
    )
    invoice_id = up.json()["invoice"]["id"]

    ver = test_client.post(f"/api/v1/verification/{invoice_id}", headers=auth_headers)
    assert ver.status_code == 200
    v_data = ver.json()
    assert v_data["verification_status"] == "REJECTED"
    assert v_data["has_errors"] is True

    flag_codes = {f["code"] for f in v_data["flags"]}
    assert "LINE_ITEM_MATH_ERROR" in flag_codes
    assert "TAX_CALCULATION_ERROR" in flag_codes
    assert "TOTAL_MISMATCH" in flag_codes
    assert "INVALID_DATE_ORDER" in flag_codes


def test_faiss_semantic_near_duplicate_detected(
    test_client: TestClient, auth_headers: dict[str, str], pdf_factory
):
    inv1 = pdf_factory(
        [
            "Vendor: Horizon Cloud Services",
            "Invoice Number: HC-5501",
            "Invoice Date: 2026-11-12",
            "Due Date: 2026-12-12",
            "Kubernetes Cluster Hosting | 4 | 250.00 | 1000.00",
            "Dedicated Load Balancer | 2 | 100.00 | 200.00",
            "Subtotal: $1200.00",
            "Tax (10%): $120.00",
            "Total Amount: $1320.00",
        ]
    )
    # Near-duplicate: different PDF bytes, slightly altered invoice number HC-5501-A, same content
    inv2 = pdf_factory(
        [
            "Vendor: Horizon Cloud Services",
            "Invoice Number: HC-5501-A",
            "Invoice Date: 2026-11-12",
            "Due Date: 2026-12-12",
            "Kubernetes Cluster Hosting | 4 | 250.00 | 1000.00",
            "Dedicated Load Balancer | 2 | 100.00 | 200.00",
            "Subtotal: $1200.00",
            "Tax (10%): $120.00",
            "Total Amount: $1320.00",
        ]
    )

    r1 = test_client.post(
        "/api/v1/invoices/upload",
        headers=auth_headers,
        files={"file": ("hc_1.pdf", inv1, "application/pdf")},
    )
    id1 = r1.json()["invoice"]["id"]
    test_client.post(f"/api/v1/verification/{id1}", headers=auth_headers)

    r2 = test_client.post(
        "/api/v1/invoices/upload",
        headers=auth_headers,
        files={"file": ("hc_2.pdf", inv2, "application/pdf")},
    )
    id2 = r2.json()["invoice"]["id"]
    ver2 = test_client.post(f"/api/v1/verification/{id2}", headers=auth_headers)
    assert ver2.status_code == 200
    v2_data = ver2.json()
    assert v2_data["is_duplicate"] is True
    assert any(f["code"] == "SEMANTIC_NEAR_DUPLICATE" for f in v2_data["flags"])
    assert v2_data["similar_invoices"][0]["invoice_id"] == id1
