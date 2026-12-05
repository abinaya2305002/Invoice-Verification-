"""Document text extraction for PDFs (pypdf) and Images (OCR abstraction)."""

import shutil
import subprocess
from pathlib import Path

from PIL import Image
from pypdf import PdfReader


def extract_text_from_pdf(file_path: Path) -> str:
    """Extract embedded text from all pages of a PDF using pypdf."""
    reader = PdfReader(str(file_path))
    pages_text: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages_text.append(text.strip())
    return "\n\n".join(pages_text).strip()


def extract_text_from_image(file_path: Path) -> tuple[str, str]:
    """Extract text from an invoice image.

    Uses Tesseract CLI if installed on PATH; otherwise reads embedded PNG/image
    text chunks (if present) or returns an empty string with a clear method note.
    """
    tesseract_bin = shutil.which("tesseract")
    if tesseract_bin:
        result = subprocess.run(
            [tesseract_bin, str(file_path), "stdout", "--psm", "6"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip(), "tesseract_ocr"

    # Check if image metadata/PNG text info carries OCR or invoice text
    try:
        with Image.open(file_path) as img:
            info_text = img.info.get("invoice_text") or img.info.get("Description") or ""
            if isinstance(info_text, bytes):
                info_text = info_text.decode("utf-8", errors="ignore")
            if info_text.strip():
                return info_text.strip(), "image_metadata"
    except OSError:
        pass

    return "", "ocr_unavailable"


def extract_raw_text(
    file_path: Path,
    file_type: str,
    raw_text_override: str | None = None,
) -> tuple[str, str]:
    """Extract raw text from an invoice file or use explicit override."""
    if raw_text_override and raw_text_override.strip():
        return raw_text_override.strip(), "override_text"

    if file_type == "pdf":
        text = extract_text_from_pdf(file_path)
        if text:
            return text, "pypdf"
        return "", "pdf_no_embedded_text"

    if file_type == "image":
        return extract_text_from_image(file_path)

    return "", "unsupported"
