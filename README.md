# 🧠 DocuMind v3 — AI Document Intelligence Platform

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Live Preview](https://img.shields.io/badge/GitHub%20Pages-Live%20Preview-a855f7)](https://sharmikamurugesan-1.github.io/DocuMind-rag-assistant/)

> **Enterprise AI Document Intelligence** built on Flask, SQLite (WAL), hybrid **BM25 + TF-IDF + LSA/SVD RRF** retrieval, contract risk & contradiction analysis, strict grounding guardrails, and a **backend-only Google Gemini adapter** (`gemini-2.5-flash`) with deterministic local fallback.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    UI["GitHub Pages / Web UI (index.html)"] -->|HTTPS + Bearer Token| API["Flask API (app.py + Gunicorn)"]
    API --> SEC["Rate Limiter & Security Headers"]
    SEC --> AUTH["JWT-like HMAC Auth + Workspace RBAC"]
    AUTH --> DB["SQLite WAL (database.py)"]
    AUTH --> STORE["Persistent File Store"]
    AUTH --> LOAD["DocumentLoader (PyMuPDF / python-docx / TXT)"]
    LOAD --> RAG["RAGEngine (rag_engine.py)"]
    RAG --> INTEL["Intelligence Layer (rag_intelligence.py)"]
    RAG --> LLM["Gemini 2.5 Flash Adapter (x-goog-api-key)"]
    LLM -->|429 / Error / No Key| FALLBACK["Local Extractive Synthesis"]
```

## 🔎 Hybrid RAG Pipeline

```mermaid
flowchart TD
    Q["User Query"] --> D["Multi-Part Decomposition & Domain Synonym Expansion"]
    D --> C1["BM25 Keyword"] & C2["TF-IDF n-gram Cosine"] & C3["Cached TruncatedSVD (LSA) Dense"]
    C1 & C2 & C3 --> RRF["Reciprocal Rank Fusion + Heading Bonus"]
    RRF --> DEDUP["Conflict-Aware Near-Duplicate Suppression"]
    DEDUP --> GATE{"Evidence Sufficient?"}
    GATE -- No --> REF["Grounded Refusal (0 Citations)"]
    GATE -- Yes --> SAN["Prompt-Injection Sanitizer + Conflict Detector"]
    SAN --> GEN["Gemini Live OR Deterministic Local Fallback"]
    GEN --> VAL["Answer Grounding Validator + Exact Page Citations"]
```

## 🗄️ Database Schema

```mermaid
erDiagram
    USERS ||--o{ WORKSPACE_MEMBERS : belongs_to
    WORKSPACES ||--o{ WORKSPACE_MEMBERS : has
    WORKSPACES ||--o{ COLLECTIONS : organizes
    WORKSPACES ||--o{ DOCUMENTS : stores
    DOCUMENTS ||--o{ CHUNKS : indexed_into
    WORKSPACES ||--o{ CONVERSATIONS : owns
    CONVERSATIONS ||--o{ MESSAGES : contains
    WORKSPACES ||--o{ QUERY_LOGS : tracks
    WORKSPACES ||--o{ AUDIT_LOGS : records
```

---

## ✨ Key Features

- **Document Management:** Multi-file upload (`PDF`, `DOCX`, `TXT`, `MD`, `CSV`), SHA-256 duplicate detection, search, collections, preview modal, re-indexing, deletion, and visibility (`workspace`, `private`, `admins`).
- **3-Channel Hybrid RAG:** Cached `BM25` + `TF-IDF (1,2)` + `TruncatedSVD` (LSA) RRF retrieval, metadata filtering (`doc_ids`, `section_filter`, `page_range`), and conflict-aware duplicate suppression.
- **Evidence-Grounded AI:** Prompt-injection sanitization, cross-document numeric contradiction detection, `grounding_score` + `unverified_numbers` checks, and `GEMINI LIVE` vs. `LOCAL HYBRID` telemetry badges.
- **Contract Business Intelligence (`GET /api/insights` & `task_type=contract_audit`):** Extracts SLAs, penalties, payment terms, amounts, dates, renewal/termination clauses, liability limits, and conflicts with honest 3-state reporting (`FOUND`, `NOT FOUND`, `INSUFFICIENTLY EXAMINED`) + Markdown report export.
- **Security:** HMAC-SHA256 tokens, password hashing (`werkzeug`), workspace isolation, RBAC (`owner`/`admin`/`member`/`viewer`), per-IP rate limiting, security response headers, and restrictive CORS (`DOCUMIND_CORS_ORIGINS`).

---

## 🚀 Quickstart

```bash
pip install -r requirements.txt
python app.py
```

Open **`http://localhost:5002`** and click **"Enter Pre-Seeded Demo Workspace"** or register an account.

### Run Tests & Retrieval Benchmark

```bash
python -u -m unittest tests/test_documind.py -v
python tests/eval_rag.py
```

---

## ⚙️ Environment Variables

Copy [`.env.example`](.env.example) to `.env` (never commit secrets):

| Variable | Description | Default |
| --- | --- | --- |
| `PORT` | Server port | `5002` |
| `DOCUMIND_SECRET_KEY` | Token signing secret | Auto-generated per boot |
| `DOCUMIND_DB_PATH` | SQLite database path | `data/documind.db` |
| `DOCUMIND_STORAGE_DIR` | Uploaded document directory | `data/storage` |
| `DOCUMIND_CORS_ORIGINS` | Allowed CORS origins | GitHub Pages + localhost |
| `DOCUMIND_RATE_LIMIT_PER_MIN` | API rate limit per IP/min | `120` |
| `GEMINI_API_KEY` | Optional Gemini API key (backend-only) | Unset (local fallback) |
| `GEMINI_MODEL` | Gemini model ID | `gemini-2.5-flash` |

---

## ☁️ Free Deployment (Render Free)

`render.yaml` is configured for **`plan: free` (`$0/month`, no paid persistent disk)**:
- Build: `pip install -r requirements.txt`
- Start: `gunicorn -w 1 -b 0.0.0.0:$PORT app:app`
- Health: `/api/health`
- **Important limitation:** Render Free uses an **ephemeral filesystem** (`/tmp/documind`); uploaded files and SQLite records reset on restart/redeploy, and services sleep after inactivity.

---

## ⚠️ Known Limitations & Honest Notes

- **Dense retrieval:** Uses lightweight `scikit-learn` `TruncatedSVD` (LSA) for Render Free `512 MB` RAM safety — **not** transformer neural embeddings (`sentence-transformers` / `torch`).
- **Cloud LLM verification:** Live Gemini API calls require `GEMINI_API_KEY` on the backend; without it, queries transparently use the local extractive engine (`answer_source: local_fallback`).
- **OCR:** Scanned image-only PDFs return a clear extraction error (OCR not yet integrated).
