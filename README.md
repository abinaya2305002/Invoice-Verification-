# AI Invoice Verification System

## Project Overview

The **AI Invoice Verification System** is an intelligent, AI-powered solution designed to simplify invoice processing, detect financial discrepancies, identify duplicate invoices, and reduce manual verification efforts.

The system aims to automate the invoice verification workflow by collecting invoice documents, extracting important information, validating financial data, and identifying potential errors. It also plans to use AI and historical problem-solving records to provide root-cause explanations and recommendations to prevent recurring invoice issues.

## Key Modules

1. **Invoice Collection** – Upload invoice documents in PDF and image formats.
2. **Invoice Data Extraction** – Extract invoice numbers, vendor details, dates, amounts, and item information using OCR and AI.
3. **Error and Duplicate Detection** – Identify duplicate invoices, amount mismatches, and other inconsistencies.
4. **Historical Problem Retrieval** – Use embeddings and FAISS to find similar previously resolved invoice issues.
5. **AI-Based Resolution** – Generate root-cause explanations and corrective recommendations.
6. **Report Generation** – Generate downloadable PDF reports containing detected issues and suggested solutions.

## Technology Stack

- **Backend:** Python, FastAPI
- **Database:** PostgreSQL
- **PDF Processing:** PyMuPDF
- **OCR:** Tesseract
- **AI/LLM:** Llama 3
- **Embeddings:** Sentence Transformers
- **Vector Search:** FAISS
- **Report Generation:** ReportLab
- **API Testing:** Swagger UI

## Current Development Status

The initial FastAPI backend prototype includes invoice upload, extraction, and verification API endpoints. Authentication and sample responses are implemented for testing. Actual PDF storage, OCR extraction, database integration, FAISS retrieval, and AI-based resolution are planned development steps.

## Project Goal

To build an intelligent invoice problem-solving agent that not only detects invoice errors but also learns from verified historical solutions, explains why issues occur, and helps organizations prevent repeated financial discrepancies.
