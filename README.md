# 🧠 DocuMind v3 — AI Document Intelligence SaaS Platform

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Enterprise AI Document Intelligence** upgraded from the original DocuMind RAG Assistant repository. Reuses the existing Flask API, sentence-aware chunker, BM25 ranking, and dark purple visual identity while adding persistent SQLite storage, hybrid vector retrieval, auth/RBAC, multi-format document management, analytics, and audit logs.

---

## Key Capabilities

- **Document Management:** Multi-file upload (`PDF`, `DOCX`, `TXT`, `MD`, `CSV`), SHA-256 duplicate detection, collections, metadata extraction, document preview, re-indexing, deletion, and access visibility (`workspace` / `private` / `admins`).
- **Hybrid RAG Engine:** Sentence-preserving page-aware chunking + **BM25 + TF-IDF Cosine Vector Similarity + Reciprocal Rank Fusion (RRF)** + reranking + strict insufficient-evidence guardrails.
- **AI Assistant:** Persistent conversation history, follow-up query expansion, multi-document filtering, clickable page-level source citation inspector, plus **Q&A**, **Summarize**, **Compare Docs**, and **Extract Fields** modes.
- **Backend-Only LLM Adapter:** Supports `OPENAI_API_KEY`, `GEMINI_API_KEY`, and `ANTHROPIC_API_KEY` via backend environment variables only. Automatically falls back to deterministic local extractive synthesis when no key is set.
- **Enterprise SaaS:** JWT-style HMAC-SHA256 authentication, workspaces, team member RBAC (`owner`, `admin`, `member`, `viewer`), real SQLite analytics dashboard, and audit logs.

---

## Quickstart

```bash
pip install -r requirements.txt
python app.py
```

Open **`http://localhost:5002`** in your browser. Click **"Enter Pre-Seeded Demo Workspace"** or register a new account.

---

## Run Tests

```bash
python -m unittest tests/test_documind.py -v
```

---

## Environment Variables

Copy `.env.example` to `.env` to configure optional LLM providers or persistence paths:

| Variable | Description | Default |
| --- | --- | --- |
| `PORT` | HTTP server port | `5002` |
| `DOCUMIND_SECRET_KEY` | Token signing secret | Auto-generated per boot |
| `DOCUMIND_DB_PATH` | SQLite database file path | `data/documind.db` |
| `DOCUMIND_STORAGE_DIR` | Persistent uploaded document directory | `data/storage` |
| `DOCUMIND_MAX_UPLOAD_MB` | Max upload size per request | `25` |
| `OPENAI_API_KEY` / `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` | Optional backend LLM provider keys | Unset (local hybrid mode) |

---

## REST API Overview

| Endpoint | Method | Description |
| --- | --- | --- |
| `/api/health` | `GET` | Service status, vector engine, LLM provider config |
| `/api/auth/register` `/api/auth/login` `/api/auth/demo` | `POST` | User auth & demo workspace access |
| `/api/auth/me` | `GET` | Current user & workspaces |
| `/api/workspaces` | `GET` / `POST` | List/create workspaces |
| `/api/workspaces/<ws_id>/members` | `GET` / `POST` | List/add team members (RBAC) |
| `/api/collections` | `GET` / `POST` | Manage document collections |
| `/api/documents` | `GET` | List indexed documents (RBAC-filtered) |
| `/api/upload` | `POST` | Multi-file ingestion with duplicate detection |
| `/api/documents/<id>/content` | `GET` | Document preview & indexed chunks |
| `/api/documents/<id>/reindex` | `POST` | Re-chunk & re-index document |
| `/api/documents/<id>` | `PATCH` / `DELETE` | Update permissions/collection or delete |
| `/api/query` | `POST` | Hybrid RAG (`qa`, `summarize`, `compare`, `extract`) |
| `/api/conversations` | `GET` / `POST` | Persistent chat threads |
| `/api/analytics` | `GET` | Live workspace & retrieval analytics |
| `/api/audit-logs` | `GET` | Security & activity audit trail |
