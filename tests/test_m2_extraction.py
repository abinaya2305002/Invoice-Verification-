"""Tests for M2: Invoice Data Extraction, Embeddings, and FAISS similarity search."""

from fastapi.testclient import TestClient


def test_extract_pdf_and_faiss_semantic_search(
    test_client: TestClient, auth_headers: dict[str, str], pdf_factory
):
    pdf_bytes = pdf_factory(
        [
            "Vendor: CloudScale Infrastructure Ltd",
            "Tax ID: GSTIN99887766",
            "Invoice Number: CS-2026-001",
            "Invoice Date: 2026-11-10",
            "Due Date: 2026-12-10",
            "GPU Compute Cluster | 2 | 500.00 | 1000.00",
            "Managed Storage | 1 | 200.00 | 200.00",
            "Subtotal: $1200.00",
            "Tax (10%): $120.00",
            "Total Amount: $1320.00",
        ]
    )
    up = test_client.post(
        "/api/v1/invoices/upload",
        headers=auth_headers,
        files={"file": ("cloudscale_001.pdf", pdf_bytes, "application/pdf")},
    )
    invoice_id = up.json()["invoice"]["id"]

    ext = test_client.post(f"/api/v1/extraction/{invoice_id}", headers=auth_headers)
    assert ext.status_code == 200
    data = ext.json()
    assert data["status"] == "EXTRACTED"
    assert data["faiss_vector_id"] == 0

    fields = data["extracted_data"]
    assert fields["vendor_name"] == "CloudScale Infrastructure Ltd"
    assert fields["invoice_number"] == "CS-2026-001"
    assert fields["invoice_date"] == "2026-11-10"
    assert fields["due_date"] == "2026-12-10"
    assert len(fields["line_items"]) == 2
    assert fields["subtotal"] == 1200.0
    assert fields["tax_rate"] == 10.0
    assert fields["tax_amount"] == 120.0
    assert fields["total_amount"] == 1320.0

    # Upload and extract a second unrelated invoice to verify FAISS ranking
    other_pdf = pdf_factory(
        [
            "Vendor: GreenLeaf Catering",
            "Invoice Number: GL-880",
            "Invoice Date: 2026-11-05",
            "Corporate Lunch Buffet | 10 | 25.00 | 250.00",
            "Subtotal: $250.00",
            "Total Amount: $250.00",
        ]
    )
    up2 = test_client.post(
        "/api/v1/invoices/upload",
        headers=auth_headers,
        files={"file": ("greenleaf_880.pdf", other_pdf, "application/pdf")},
    )
    other_id = up2.json()["invoice"]["id"]
    ext2 = test_client.post(f"/api/v1/extraction/{other_id}", headers=auth_headers)
    assert ext2.status_code == 200

    # Semantic search via FAISS should rank CloudScale #1
    search = test_client.get(
        "/api/v1/extraction/search",
        params={"q": "CloudScale GPU Compute Cluster 1320"},
        headers=auth_headers,
    )
    assert search.status_code == 200
    s_data = search.json()
    assert s_data["total_indexed"] == 2
    assert s_data["matches"][0]["invoice_id"] == invoice_id
    assert s_data["matches"][0]["similarity_score"] > s_data["matches"][1]["similarity_score"]


def test_extract_image_with_ocr_override(
    test_client: TestClient, auth_headers: dict[str, str], png_factory
):
    png_bytes = png_factory()
    up = test_client.post(
        "/api/v1/invoices/upload",
        headers=auth_headers,
        files={"file": ("scan.png", png_bytes, "image/png")},
    )
    invoice_id = up.json()["invoice"]["id"]

    ext = test_client.post(
        f"/api/v1/extraction/{invoice_id}",
        headers=auth_headers,
        json={
            "raw_text_override": (
                "Vendor: Office Supplies Co\n"
                "Invoice Number: OSC-77\n"
                "Invoice Date: 2026-11-01\n"
                "Subtotal: 100.00\n"
                "Tax (5%): 5.00\n"
                "Total Amount: 105.00"
            )
        },
    )
    assert ext.status_code == 200
    assert ext.json()["extracted_data"]["vendor_name"] == "Office Supplies Co"
    assert ext.json()["extracted_data"]["total_amount"] == 105.0
