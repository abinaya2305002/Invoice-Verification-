# Product Development Playbook: Invoice Verification & Processing AI Agent

## 1. Problem Statement
Finance teams receive vendor invoices across mixed formats (PDFs and scanned/photographed images). Staff currently inspect each document manually to detect duplicates, line-item math mistakes, tax discrepancies, and missing fields—causing payment delays, human error, and audit friction.

**Goal:** Build an automated **Invoice Verification & Processing Web Application + AI Agent** with modular architecture, fast vector-based duplicate detection, LLM-powered structured extraction, and exportable audit reports.

---

## 2. Full System Planning Blueprint (End-to-End Stack)

| Layer | Planned Technology | Scope in Current Deliverable |
|---|---|---|
| **Frontend (UI)** | **Streamlit** (Dashboard, Upload UI, Audit Review Screens, UI Screenshots) | **Planned Only** (Backend-only build per interview scope) |
| **Backend API** | **Python + FastAPI** (REST API, OpenAPI/Swagger, Pydantic validation) | **Implemented** |
| **Authentication** | **JWT (PyJWT HS256)** + PBKDF2-HMAC password hashing | **Implemented** |
| **Embedding & Vector Search** | **Dense Text Embeddings + FAISS (`IndexFlatIP`)** | **Implemented** |
| **AI Model / Agent** | **Llama 3** (Groq `llama-3.3-70b-versatile` / local Ollama `llama3` + deterministic fallback) | **Implemented** |
| **PDF Generator** | **ReportLab** (Verification & Error Audit PDF Reports) | **Implemented** |
| **Database** | **SQLite + SQLAlchemy 2.0** (PostgreSQL-ready ORM) | **Implemented** |

### Planned Streamlit Frontend Architecture (For Reference / Future Integration)
1. **Login / Auth Screen**: Calls `POST /api/v1/auth/login`, stores JWT Bearer token in `st.session_state`.
2. **M1 — Upload & Queue Page**: Drag-and-drop PDF/image uploader calling `POST /api/v1/invoices/upload` or `/batch-upload`, displaying SHA-256 duplicate warnings immediately.
3. **M2 — Extraction Inspector**: Side-by-side preview of uploaded invoice and structured JSON fields from `POST /api/v1/extraction/{invoice_id}`, plus semantic search bar (`GET /api/v1/extraction/search?q=...`).
4. **M3 — Verification & Audit Dashboard**: Displays `APPROVED` / `NEEDS_REVIEW` / `REJECTED` status badges, risk score gauge (0–100), error flags table, FAISS similar-invoice matches, AI Agent explanation, and one-click download button for `GET /api/v1/verification/{invoice_id}/report.pdf`.

---

## 3. Implemented Backend Modules (M1, M2, M3)

### M1: Invoice Collection (`app/services/m1_collection.py`, `app/api/routes/m1_collection.py`)
- **Accepted Formats:** `.pdf`, `.png`, `.jpg`, `.jpeg`, `.tiff`, `.tif`, `.bmp`, `.webp` (up to 20 MB).
- **Validation:** Verifies file signature (`%PDF` header for PDFs; `PIL.Image.verify()` for images).
- **Exact Binary Deduplication:** Computes `SHA-256` hash on upload and links `exact_duplicate_of_id` if an identical file already exists.
- **Lifecycle Tracking:** `COLLECTED -> EXTRACTED -> VERIFIED | FLAGGED`.

### M2: Invoice Data Extraction & FAISS Indexing (`app/services/m2_extraction.py`)
- **Text Extraction (`ocr_extractor.py`):**
  - PDFs parsed via `pypdf`.
  - Images routed via Tesseract OCR (when installed) or image metadata / `raw_text_override`.
- **Llama 3 AI Agent (`llm_agent.py`):**
  - Extracts structured Pydantic fields: `vendor_name`, `vendor_email`, `vendor_tax_id`, `invoice_number`, `invoice_date`, `due_date`, `currency`, `line_items[]`, `subtotal`, `tax_rate`, `tax_amount`, `discount_amount`, `total_amount`, `payment_terms`, and `confidence_score`.
  - Supports **Groq Llama 3**, **Ollama local Llama 3**, and an **offline deterministic fallback** so demos and tests work without external API keys.
- **FAISS Vector Index (`embedding_faiss.py`):**
  - Generates L2-normalized 384-d embeddings over canonical invoice text.
  - Persists vectors in `faiss.IndexFlatIP` (cosine similarity) on disk (`storage/faiss/`).

### M3: Error Detection & ReportLab PDF (`app/services/m3_error_detection.py`, `report_generator.py`)
Runs 5 verification layers:
1. **Exact Duplicates:** SHA-256 hash match & normalized `(vendor_name, invoice_number)` match.
2. **Semantic Near-Duplicates (FAISS):** Cosine similarity >= `0.88` against historical invoices catches re-scans, tweaked invoice numbers, or re-submissions.
3. **Mathematical Integrity:** Line-item `qty * unit_price == amount`, `sum(line_items) == subtotal`, `subtotal * tax_rate% == tax_amount`, and `subtotal + tax - discount == total_amount`.
4. **Completeness, Date & Policy Checks:** Missing required fields, non-positive totals, `due_date < invoice_date`, future invoice dates, high-value approval threshold (`>= $10,000`).
5. **Llama 3 Audit Synthesis & ReportLab PDF:** Produces risk score (0–100), decision (`APPROVED` / `NEEDS_REVIEW` / `REJECTED`), natural-language explanation, and downloadable PDF report (`/api/v1/verification/{invoice_id}/report.pdf`).

---

## 4. Running the Backend Locally

```powershell
cd C:\Users\abina\.gemini\antigravity\scratch\invoice-verification-backend
.\.venv\Scripts\activate
uvicorn app.main:app --reload --port 8000
```

Open interactive Swagger UI at `http://127.0.0.1:8000/docs`.

---

## 5. Key Interview Talking Points
- **Why FAISS `IndexFlatIP` with L2 normalization?** Inner product on unit vectors equals exact cosine similarity, giving deterministic, millisecond-level duplicate retrieval across thousands of invoices.
- **Why combine deterministic math rules with Llama 3?** LLMs excel at unstructured layout parsing and audit explanations, while deterministic arithmetic and exact hash checks guarantee 100% precision on accounting math and compliance rules (zero LLM hallucination risk on totals).
- **Why JWT + SQLAlchemy + Pydantic?** Stateless auth scales horizontally across Streamlit/web clients, Pydantic enforces strict LLM JSON output contracts, and SQLAlchemy keeps storage portable from SQLite to PostgreSQL.
