"""Pytest fixtures providing isolated DB, upload storage, FAISS index, and ReportLab sample PDFs."""

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.core.database import Base, get_db
from app.main import app
from app.services.embedding_faiss import faiss_store


def create_sample_invoice_pdf(lines: list[str]) -> bytes:
    """Create an in-memory PDF document containing the supplied text lines."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    y = 750
    for line in lines:
        c.drawString(50, y, line)
        y -= 18
    c.save()
    return buf.getvalue()


def create_sample_png() -> bytes:
    """Create a valid in-memory PNG image."""
    buf = io.BytesIO()
    img = Image.new("RGB", (200, 80), color=(255, 255, 255))
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def test_client(tmp_path: Path):
    """Provide an isolated FastAPI TestClient per test function."""
    db_file = tmp_path / "test_invoices.db"
    upload_dir = tmp_path / "uploads"
    faiss_dir = tmp_path / "faiss"
    report_dir = tmp_path / "reports"

    settings.upload_dir = str(upload_dir)
    settings.faiss_dir = str(faiss_dir)
    settings.report_dir = str(report_dir)
    settings.llm_provider = "fallback"  # deterministic offline tests
    settings.ensure_directories()

    faiss_store.reset_path(str(faiss_dir))

    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()
    engine.dispose()


@pytest.fixture()
def pdf_factory():
    """Factory fixture returning an in-memory PDF bytes builder."""
    return create_sample_invoice_pdf


@pytest.fixture()
def png_factory():
    """Factory fixture returning an in-memory PNG bytes builder."""
    return create_sample_png


@pytest.fixture()
def auth_headers(test_client: TestClient) -> dict[str, str]:
    """Register a test finance user and return Bearer authorization headers."""
    resp = test_client.post(
        "/api/v1/auth/register",
        json={
            "username": "finance_tester",
            "email": "tester@example.com",
            "password": "StrongPassword123!",
            "full_name": "Finance Tester",
        },
    )
    assert resp.status_code == 201
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
