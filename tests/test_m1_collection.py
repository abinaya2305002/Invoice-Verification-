"""Tests for M1: Invoice Collection module."""

from fastapi.testclient import TestClient


def test_upload_pdf_and_image_and_detect_exact_hash_duplicate(
    test_client: TestClient, auth_headers: dict[str, str], pdf_factory, png_factory
):
    pdf_bytes = pdf_factory(["Acme Corp", "Invoice Number: INV-100", "Total: $100.00"])
    png_bytes = png_factory()

    r1 = test_client.post(
        "/api/v1/invoices/upload",
        headers=auth_headers,
        files={"file": ("invoice_100.pdf", pdf_bytes, "application/pdf")},
    )
    assert r1.status_code == 201
    d1 = r1.json()
    assert d1["is_exact_file_duplicate"] is False
    assert d1["invoice"]["file_type"] == "pdf"
    assert d1["invoice"]["status"] == "COLLECTED"

    # Re-upload exact same PDF bytes -> exact duplicate detected at M1
    r2 = test_client.post(
        "/api/v1/invoices/upload",
        headers=auth_headers,
        files={"file": ("invoice_100_copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert r2.status_code == 201
    d2 = r2.json()
    assert d2["is_exact_file_duplicate"] is True
    assert d2["invoice"]["exact_duplicate_of_id"] == d1["invoice"]["id"]

    # Upload PNG image
    r3 = test_client.post(
        "/api/v1/invoices/upload",
        headers=auth_headers,
        files={"file": ("receipt.png", png_bytes, "image/png")},
    )
    assert r3.status_code == 201
    assert r3.json()["invoice"]["file_type"] == "image"

    # List invoices
    listing = test_client.get("/api/v1/invoices", headers=auth_headers)
    assert listing.status_code == 200
    assert listing.json()["total"] == 3

    # Delete one invoice
    del_resp = test_client.delete(f"/api/v1/invoices/{d2['invoice']['id']}", headers=auth_headers)
    assert del_resp.status_code == 204


def test_reject_unsupported_or_corrupted_file(
    test_client: TestClient, auth_headers: dict[str, str]
):
    bad_ext = test_client.post(
        "/api/v1/invoices/upload",
        headers=auth_headers,
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_ext.status_code == 415

    fake_pdf = test_client.post(
        "/api/v1/invoices/upload",
        headers=auth_headers,
        files={"file": ("fake.pdf", b"NOT A PDF", "application/pdf")},
    )
    assert fake_pdf.status_code == 400
