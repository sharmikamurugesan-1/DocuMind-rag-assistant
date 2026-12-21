"""
DocuMind — Production-Oriented REST API Server
Reuses the existing Flask + RAGEngine + DocumentLoader architecture and extends it with:
- Persistent SQLite storage (users, workspaces, RBAC, collections, docs, chunks, conversations, audit logs)
- Secure multi-file uploads (PDF, DOCX, TXT, MD, CSV) with SHA-256 duplicate detection
- Document preview, re-indexing, permissions (workspace/private/admins), and deletion
- Hybrid RAG (BM25 + TF-IDF vector RRF) with multi-doc filtering, summarization, comparison, extraction
- Backend-only LLM credential handling & real analytics/telemetry
"""

import os
import time
import shutil
import threading
from collections import defaultdict, deque
from functools import wraps
from typing import Optional, Dict, Any
from flask import Flask, request, jsonify, send_from_directory, send_file, g
from flask_cors import CORS
from werkzeug.utils import secure_filename

from database import Database
from storage_backend import LocalStorageProvider
from rag_engine import RAGEngine, SKLEARN_AVAILABLE
from rag_intelligence import analyze_contracts
from document_loader import DocumentLoader, SUPPORTED_EXTENSIONS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STORAGE_DIR = os.environ.get("DOCUMIND_STORAGE_DIR", os.path.join(BASE_DIR, "data", "storage"))
os.makedirs(STORAGE_DIR, exist_ok=True)

MAX_UPLOAD_BYTES = int(os.environ.get("DOCUMIND_MAX_UPLOAD_MB", "25")) * 1024 * 1024
DEMO_EMAIL = "demo@documind.local"
DEMO_PASSWORD = os.environ.get("DOCUMIND_DEMO_PASSWORD", "DocuMindDemo2026!")


def create_app(db_path: Optional[str] = None, storage_dir: Optional[str] = None) -> Flask:
    app = Flask(__name__, static_folder=BASE_DIR)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    raw_origins = os.environ.get(
        "DOCUMIND_CORS_ORIGINS",
        "https://sharmikamurugesan-1.github.io,http://localhost:5002,http://127.0.0.1:5002",
    )
    allowed_origins = [o.strip().rstrip("/") for o in raw_origins.split(",") if o.strip()]
    CORS(
        app,
        resources={r"/api/*": {"origins": allowed_origins}},
        allow_headers=["Content-Type", "Authorization", "X-Auth-Token", "X-Workspace-Id"],
        methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    )

    active_storage = storage_dir or STORAGE_DIR
    storage = LocalStorageProvider(active_storage)

    db_backend_name = (os.environ.get("DOCUMIND_DB_BACKEND") or "sqlite").strip().lower()
    if db_backend_name == "firestore" and db_path is None:
        from firestore_backend import init_firestore_client, FirestoreDatabase
        db = FirestoreDatabase(init_firestore_client())
    else:
        db_backend_name = "sqlite"
        db = Database(db_path) if db_path else Database()
    rag = RAGEngine(chunk_size=250, overlap=40, similarity_threshold=0.12)
    loader = DocumentLoader()

    app.config["DB"] = db
    app.config["DB_BACKEND"] = db_backend_name
    app.config["STORAGE"] = storage
    app.config["RAG"] = rag
    app.config["LOADER"] = loader
    app.config["STORAGE_DIR"] = active_storage

    def _ws_storage(workspace_id: str) -> str:
        path = os.path.join(active_storage, secure_filename(workspace_id))
        os.makedirs(path, exist_ok=True)
        return path

    def _ingest_local_file(
        file_path: str,
        original_filename: str,
        workspace_id: str,
        user_id: Optional[str],
        user_email: Optional[str],
        collection_id: Optional[str] = None,
        visibility: str = "workspace",
        allow_duplicate: bool = False,
        chunk_size: int = 250,
        overlap: int = 40,
    ) -> Dict[str, Any]:
        doc_info = loader.load_file(file_path, original_filename=original_filename)

        if not allow_duplicate:
            dup = db.find_duplicate_document(workspace_id, doc_info["content_hash"])
            if dup:
                return {"duplicate": True, "existing_document": dup}

        doc_id = db.new_id("doc")
        safe_name = secure_filename(original_filename) or f"{doc_id}{doc_info['file_ext']}"
        stored_name = f"{doc_id}_{safe_name}"
        storage.upload(workspace_id, stored_name, file_path)

        chunks = rag.chunk_pages(
            doc_info["pages"],
            source_name=original_filename,
            doc_id=doc_id,
            chunk_size=chunk_size,
            overlap=overlap,
        )
        doc_record = {
            "id": doc_id,
            "workspace_id": workspace_id,
            "collection_id": collection_id or None,
            "uploaded_by": user_id,
            "filename": original_filename,
            "stored_filename": stored_name,
            "file_ext": doc_info["file_ext"],
            "mime_type": doc_info["mime_type"],
            "file_size": doc_info["file_size"],
            "content_hash": doc_info["content_hash"],
            "page_count": doc_info["total_pages"],
            "word_count": doc_info["word_count"],
            "char_count": doc_info["char_count"],
            "status": "indexed",
            "visibility": visibility if visibility in ("workspace", "private", "admins") else "workspace",
            "metadata": doc_info["metadata"],
            "created_at": db.now_iso(),
            "indexed_at": db.now_iso(),
        }
        db.save_document(doc_record, chunks)
        db.log_audit(
            workspace_id=workspace_id,
            user_id=user_id,
            user_email=user_email,
            action="document.upload",
            resource_type="document",
            resource_id=doc_id,
            details={"filename": original_filename, "chunks": len(chunks), "pages": doc_info["total_pages"]},
        )
        doc_record["chunk_count"] = len(chunks)
        return {"duplicate": False, "document": doc_record}

    def _seed_demo_workspace() -> Dict[str, Any]:
        existing = db.get_user_by_email(DEMO_EMAIL)
        if existing:
            workspaces = db.get_user_workspaces(existing["id"])
            return {"user": existing, "workspace": workspaces[0] if workspaces else None}

        user, workspace = db.create_user(DEMO_EMAIL, "Demo Analyst", DEMO_PASSWORD)
        # Seed sample SLA document if available
        sample_path = os.path.join(BASE_DIR, "sample_docs", "sla_agreement.txt")
        if os.path.exists(sample_path):
            cols = db.list_collections(workspace["id"])
            col_id = cols[0]["id"] if cols else None
            try:
                _ingest_local_file(
                    sample_path,
                    "sla_agreement.txt",
                    workspace_id=workspace["id"],
                    user_id=user["id"],
                    user_email=user["email"],
                    collection_id=col_id,
                )
            except Exception:
                pass
        return {"user": user, "workspace": workspace}

    # Ensure demo workspace exists on boot so the app has real sample data immediately
    _seed_demo_workspace()

    # ---------- Auth Helpers ----------
    def _extract_token() -> Optional[str]:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.lower().startswith("bearer "):
            return auth_header[7:].strip()
        return request.headers.get("X-Auth-Token")

    def require_auth(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            token = _extract_token()
            if not token:
                return jsonify({"error": "Authentication required."}), 401
            payload = db.verify_token(token)
            if not payload:
                return jsonify({"error": "Invalid or expired session token."}), 401
            user = db.get_user_by_id(payload["sub"])
            if not user:
                return jsonify({"error": "User account not found."}), 401
            g.user = user
            return fn(*args, **kwargs)

        return wrapper

    def _resolve_workspace(user_id: str, explicit_ws_id: Optional[str] = None):
        ws_id = explicit_ws_id or request.headers.get("X-Workspace-Id") or request.args.get("workspace_id")
        workspaces = db.get_user_workspaces(user_id)
        if not workspaces:
            return None, None
        if ws_id:
            role = db.get_workspace_role(ws_id, user_id)
            if not role:
                return None, None
            return ws_id, role
        return workspaces[0]["id"], workspaces[0]["role"]

    # ---------- Security Headers & Lightweight Rate Limiter ----------
    rate_lock = threading.Lock()
    rate_buckets: Dict[str, deque] = defaultdict(deque)
    RATE_LIMIT_MAX = int(os.environ.get("DOCUMIND_RATE_LIMIT_PER_MIN", "120"))

    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    def _check_rate_limit(bucket_key: str, limit: int = RATE_LIMIT_MAX, window: int = 60):
        now = time.time()
        with rate_lock:
            dq = rate_buckets[bucket_key]
            while dq and now - dq[0] > window:
                dq.popleft()
            if len(dq) >= limit:
                return False
            dq.append(now)
            return True

    @app.before_request
    def enforce_rate_limit():
        if request.path.startswith("/api/") and request.path != "/api/health" and request.method != "OPTIONS":
            client_ip = (request.headers.get("X-Forwarded-For") or request.remote_addr or "local").split(",")[0].strip()
            limit = int(os.environ.get("DOCUMIND_AUTH_RATE_LIMIT", "30")) if request.path.startswith("/api/auth/") else RATE_LIMIT_MAX
            if not _check_rate_limit(f"{client_ip}:{request.path.startswith('/api/auth/')}", limit=limit):
                resp = jsonify({"error": "Rate limit exceeded. Please retry shortly."})
                resp.headers["Retry-After"] = "60"
                return resp, 429

    # ---------- Error Handlers ----------
    @app.errorhandler(413)
    def file_too_large(_e):
        return jsonify({"error": f"File exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB)."}), 413

    # ---------- Frontend Static Hosting ----------
    @app.route("/", methods=["GET"])
    def serve_index():
        return send_from_directory(BASE_DIR, "index.html")

    # ---------- Health & System Info ----------
    @app.route("/api/health", methods=["GET"])
    def health():
        llm_info = rag.get_configured_provider()
        return jsonify({
            "status": "online",
            "service": "DocuMind Enterprise Document Intelligence Platform",
            "version": "3.0.0",
            "database": "firestore" if db_backend_name == "firestore" else "sqlite_wal",
            "db_backend": db_backend_name,
            "storage_provider": storage.name,
            "storage_persistent_on_ephemeral": storage.persistent_on_ephemeral_host,
            "vector_engine": "hybrid_bm25_tfidf_lsa_rrf" if SKLEARN_AVAILABLE else "bm25_only",
            "llm_provider": llm_info,
            "supported_formats": sorted(SUPPORTED_EXTENSIONS),
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
            "capabilities": [
                "auth_jwt_rbac",
                "workspaces_collections",
                "multi_file_upload_pdf_docx_txt",
                "duplicate_detection_sha256",
                "hybrid_bm25_tfidf_rrf_retrieval",
                "multi_document_qa_citations",
                "summarization_comparison_extraction",
                "conversation_persistence",
                "audit_logs_and_analytics",
            ],
        })

    # ---------- Auth Endpoints ----------
    @app.route("/api/auth/register", methods=["POST"])
    def register():
        data = request.get_json(force=True, silent=True) or {}
        email = (data.get("email") or "").strip().lower()
        name = (data.get("name") or "").strip()
        password = data.get("password") or ""
        if not email or "@" not in email:
            return jsonify({"error": "Please provide a valid email address."}), 400
        if len(password) < 6:
            return jsonify({"error": "Password must be at least 6 characters long."}), 400
        try:
            user, workspace = db.create_user(email=email, name=name or email.split("@")[0], password=password)
        except Exception:
            return jsonify({"error": "An account with this email already exists."}), 409

        db.log_audit(workspace["id"], user["id"], user["email"], "auth.register", "user", user["id"])
        token = db.create_token(user["id"], user["email"])
        return jsonify({"token": token, "user": user, "workspaces": [workspace]}), 201

    @app.route("/api/auth/login", methods=["POST"])
    def login():
        data = request.get_json(force=True, silent=True) or {}
        email = (data.get("email") or "").strip().lower()
        password = data.get("password") or ""
        user = db.authenticate_user(email, password)
        if not user:
            return jsonify({"error": "Invalid email or password."}), 401
        workspaces = db.get_user_workspaces(user["id"])
        if workspaces:
            db.log_audit(workspaces[0]["id"], user["id"], user["email"], "auth.login", "user", user["id"])
        token = db.create_token(user["id"], user["email"])
        return jsonify({"token": token, "user": user, "workspaces": workspaces})

    @app.route("/api/auth/demo", methods=["POST"])
    def demo_login():
        seeded = _seed_demo_workspace()
        user = seeded["user"]
        workspaces = db.get_user_workspaces(user["id"])
        token = db.create_token(user["id"], user["email"])
        return jsonify({"token": token, "user": user, "workspaces": workspaces, "demo": True})

    @app.route("/api/auth/me", methods=["GET"])
    @require_auth
    def me():
        return jsonify({"user": g.user, "workspaces": db.get_user_workspaces(g.user["id"])})

    # ---------- Workspaces & Team RBAC ----------
    @app.route("/api/workspaces", methods=["GET"])
    @require_auth
    def list_workspaces():
        return jsonify(db.get_user_workspaces(g.user["id"]))

    @app.route("/api/workspaces", methods=["POST"])
    @require_auth
    def create_workspace():
        data = request.get_json(force=True, silent=True) or {}
        name = (data.get("name") or "").strip()
        if not name:
            return jsonify({"error": "Workspace name is required."}), 400
        ws = db.create_workspace(name, g.user["id"])
        db.log_audit(ws["id"], g.user["id"], g.user["email"], "workspace.create", "workspace", ws["id"], {"name": name})
        return jsonify(ws), 201

    @app.route("/api/workspaces/<ws_id>/members", methods=["GET"])
    @require_auth
    def get_members(ws_id: str):
        role = db.get_workspace_role(ws_id, g.user["id"])
        if not role:
            return jsonify({"error": "Access denied."}), 403
        return jsonify(db.get_workspace_members(ws_id))

    @app.route("/api/workspaces/<ws_id>/members", methods=["POST"])
    @require_auth
    def add_member(ws_id: str):
        role = db.get_workspace_role(ws_id, g.user["id"])
        if role not in ("owner", "admin"):
            return jsonify({"error": "Only workspace owners or admins can manage members."}), 403
        data = request.get_json(force=True, silent=True) or {}
        ok, msg = db.add_workspace_member(ws_id, data.get("email", ""), data.get("role", "member"))
        if not ok:
            return jsonify({"error": msg}), 400
        db.log_audit(ws_id, g.user["id"], g.user["email"], "member.add", "workspace_member", data.get("email"), {"role": data.get("role", "member")})
        return jsonify({"message": msg, "members": db.get_workspace_members(ws_id)})

    @app.route("/api/workspaces/<ws_id>/members/<member_user_id>", methods=["DELETE"])
    @require_auth
    def remove_member(ws_id: str, member_user_id: str):
        role = db.get_workspace_role(ws_id, g.user["id"])
        if role not in ("owner", "admin"):
            return jsonify({"error": "Only workspace owners or admins can remove members."}), 403
        if not db.remove_workspace_member(ws_id, member_user_id):
            return jsonify({"error": "Cannot remove workspace owner or member not found."}), 400
        db.log_audit(ws_id, g.user["id"], g.user["email"], "member.remove", "workspace_member", member_user_id)
        return jsonify({"message": "Member removed."})

    # ---------- Collections ----------
    @app.route("/api/collections", methods=["GET"])
    @require_auth
    def list_collections():
        ws_id, role = _resolve_workspace(g.user["id"])
        if not ws_id:
            return jsonify({"error": "Workspace not found or access denied."}), 403
        return jsonify(db.list_collections(ws_id))

    @app.route("/api/collections", methods=["POST"])
    @require_auth
    def create_collection():
        ws_id, role = _resolve_workspace(g.user["id"])
        if not ws_id or role == "viewer":
            return jsonify({"error": "Insufficient permissions to create collections."}), 403
        data = request.get_json(force=True, silent=True) or {}
        name = (data.get("name") or "").strip()
        if not name:
            return jsonify({"error": "Collection name is required."}), 400
        col = db.create_collection(ws_id, name, data.get("description", ""), g.user["id"])
        db.log_audit(ws_id, g.user["id"], g.user["email"], "collection.create", "collection", col["id"], {"name": name})
        return jsonify(col), 201

    @app.route("/api/collections/<col_id>", methods=["DELETE"])
    @require_auth
    def delete_collection(col_id: str):
        ws_id, role = _resolve_workspace(g.user["id"])
        if not ws_id or role not in ("owner", "admin", "member"):
            return jsonify({"error": "Insufficient permissions."}), 403
        if not db.delete_collection(ws_id, col_id):
            return jsonify({"error": "Collection not found."}), 404
        db.log_audit(ws_id, g.user["id"], g.user["email"], "collection.delete", "collection", col_id)
        return jsonify({"message": "Collection deleted."})

    # ---------- Documents ----------
    @app.route("/api/documents", methods=["GET"])
    @require_auth
    def get_documents():
        ws_id, role = _resolve_workspace(g.user["id"])
        if not ws_id:
            return jsonify({"error": "Workspace not found or access denied."}), 403
        col_id = request.args.get("collection_id") or None
        docs = db.list_documents(ws_id, collection_id=col_id, user_id=g.user["id"], role=role)
        # Keep backward-compatible field aliases (`chunks_count`, `indexed_at`)
        for d in docs:
            d["chunks_count"] = d.get("chunk_count", 0)
        return jsonify(docs)

    @app.route("/api/upload", methods=["POST"])
    @require_auth
    def upload_document():
        ws_id, role = _resolve_workspace(g.user["id"])
        if not ws_id or role == "viewer":
            return jsonify({"error": "Insufficient permissions to upload documents."}), 403

        files = []
        if "files" in request.files:
            files.extend(request.files.getlist("files"))
        if "file" in request.files:
            files.extend(request.files.getlist("file"))
        files = [f for f in files if f and f.filename]
        if not files:
            return jsonify({"error": "No file uploaded. Provide 'file' or 'files' in multipart form data."}), 400

        collection_id = request.form.get("collection_id") or None
        visibility = request.form.get("visibility") or "workspace"
        allow_dup = request.form.get("allow_duplicate", "false").lower() == "true"

        results = []
        errors = []
        temp_dir = os.path.join(_ws_storage(ws_id), "_tmp")
        os.makedirs(temp_dir, exist_ok=True)

        for file in files:
            orig_name = os.path.basename(file.filename)
            ext = os.path.splitext(orig_name)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                errors.append({"filename": orig_name, "error": f"Unsupported file format '{ext}'."})
                continue
            safe_tmp = os.path.join(temp_dir, f"{db.new_id('tmp')}_{secure_filename(orig_name)}")
            file.save(safe_tmp)
            try:
                res = _ingest_local_file(
                    safe_tmp,
                    original_filename=orig_name,
                    workspace_id=ws_id,
                    user_id=g.user["id"],
                    user_email=g.user["email"],
                    collection_id=collection_id,
                    visibility=visibility,
                    allow_duplicate=allow_dup,
                )
                if res.get("duplicate"):
                    errors.append({
                        "filename": orig_name,
                        "error": f"Duplicate detected: identical content already exists as '{res['existing_document']['filename']}'.",
                        "duplicate": True,
                        "existing_document": res["existing_document"],
                    })
                else:
                    results.append(res["document"])
            except Exception as exc:
                errors.append({"filename": orig_name, "error": str(exc)})
            finally:
                if os.path.exists(safe_tmp):
                    os.remove(safe_tmp)

        if not results and errors:
            status_code = 409 if any(e.get("duplicate") for e in errors) else 400
            return jsonify({"error": errors[0]["error"], "errors": errors, "uploaded": []}), status_code

        total_chunks = sum(d.get("chunk_count", 0) for d in results)
        return jsonify({
            "message": f"Successfully indexed {len(results)} document(s).",
            "uploaded": results,
            "errors": errors,
            "chunks_created": total_chunks,
        }), 201

    @app.route("/api/documents/<doc_id>", methods=["GET"])
    @require_auth
    def get_document_detail(doc_id: str):
        ws_id, role = _resolve_workspace(g.user["id"])
        if not ws_id:
            return jsonify({"error": "Access denied."}), 403
        doc = db.get_document(ws_id, doc_id)
        if not doc:
            return jsonify({"error": "Document not found."}), 404
        if not db.can_view_document(doc, g.user["id"], role):
            return jsonify({"error": "You do not have permission to view this document."}), 403
        chunks = db.get_chunks(ws_id, doc_ids=[doc_id])
        doc["chunks"] = chunks
        return jsonify(doc)

    @app.route("/api/documents/<doc_id>/content", methods=["GET"])
    @require_auth
    def get_document_preview(doc_id: str):
        ws_id, role = _resolve_workspace(g.user["id"])
        if not ws_id:
            return jsonify({"error": "Access denied."}), 403
        doc = db.get_document(ws_id, doc_id)
        if not doc or not db.can_view_document(doc, g.user["id"], role):
            return jsonify({"error": "Document not found or access denied."}), 404
        chunks = db.get_chunks(ws_id, doc_ids=[doc_id])
        return jsonify({
            "id": doc["id"],
            "filename": doc["filename"],
            "page_count": doc["page_count"],
            "word_count": doc["word_count"],
            "metadata": doc.get("metadata", {}),
            "chunks": chunks,
        })

    @app.route("/api/documents/<doc_id>/download", methods=["GET"])
    @require_auth
    def download_document(doc_id: str):
        ws_id, role = _resolve_workspace(g.user["id"])
        if not ws_id:
            return jsonify({"error": "Access denied."}), 403
        doc = db.get_document(ws_id, doc_id)
        if not doc or not db.can_view_document(doc, g.user["id"], role):
            return jsonify({"error": "Document not found or access denied."}), 404
        path = storage.download_path(ws_id, doc["stored_filename"])
        if not path:
            return jsonify({"error": "Stored file is no longer available on this host."}), 404
        db.log_audit(ws_id, g.user["id"], g.user["email"], "document.download", "document", doc_id, {"filename": doc["filename"]})
        resp = send_file(path, as_attachment=True, download_name=doc["filename"])
        resp.headers["X-Content-SHA256"] = doc.get("content_hash", "")
        return resp

    @app.route("/api/documents/<doc_id>", methods=["PATCH"])
    @require_auth
    def update_document(doc_id: str):
        ws_id, role = _resolve_workspace(g.user["id"])
        if not ws_id or role == "viewer":
            return jsonify({"error": "Insufficient permissions."}), 403
        data = request.get_json(force=True, silent=True) or {}
        ok = db.update_document(
            ws_id,
            doc_id,
            collection_id=data.get("collection_id") if "collection_id" in data else None,
            visibility=data.get("visibility"),
        )
        if not ok:
            return jsonify({"error": "Document not found or no valid updates provided."}), 404
        db.log_audit(ws_id, g.user["id"], g.user["email"], "document.update", "document", doc_id, data)
        return jsonify(db.get_document(ws_id, doc_id))

    @app.route("/api/documents/<doc_id>/reindex", methods=["POST"])
    @require_auth
    def reindex_document(doc_id: str):
        ws_id, role = _resolve_workspace(g.user["id"])
        if not ws_id or role == "viewer":
            return jsonify({"error": "Insufficient permissions."}), 403
        doc = db.get_document(ws_id, doc_id)
        if not doc:
            return jsonify({"error": "Document not found."}), 404
        file_path = os.path.join(_ws_storage(ws_id), doc["stored_filename"])
        if not os.path.exists(file_path):
            return jsonify({"error": "Original stored file missing; cannot re-index."}), 404

        data = request.get_json(force=True, silent=True) or {}
        chunk_size = max(80, min(1000, int(data.get("chunk_size", 250))))
        overlap = max(0, min(200, int(data.get("overlap", 40))))

        doc_info = loader.load_file(file_path, original_filename=doc["filename"])
        chunks = rag.chunk_pages(doc_info["pages"], source_name=doc["filename"], doc_id=doc_id, chunk_size=chunk_size, overlap=overlap)
        db.replace_document_chunks(
            doc_id,
            ws_id,
            chunks,
            {"page_count": doc_info["total_pages"], "word_count": doc_info["word_count"], "char_count": doc_info["char_count"]},
        )
        db.log_audit(ws_id, g.user["id"], g.user["email"], "document.reindex", "document", doc_id, {"chunks": len(chunks), "chunk_size": chunk_size})
        return jsonify({"message": f"Re-indexed {doc['filename']}.", "chunks_count": len(chunks), "document": db.get_document(ws_id, doc_id)})

    @app.route("/api/documents/<doc_id>", methods=["DELETE"])
    @require_auth
    def delete_document(doc_id: str):
        ws_id, role = _resolve_workspace(g.user["id"])
        if not ws_id or role == "viewer":
            return jsonify({"error": "Insufficient permissions to delete documents."}), 403
        doc = db.delete_document(ws_id, doc_id)
        if not doc:
            return jsonify({"error": "Document not found."}), 404
        storage.delete(ws_id, doc["stored_filename"])
        db.log_audit(ws_id, g.user["id"], g.user["email"], "document.delete", "document", doc_id, {"filename": doc["filename"]})
        return jsonify({"message": f"Deleted {doc['filename']}.", "id": doc_id})

    # ---------- Conversations ----------
    @app.route("/api/conversations", methods=["GET"])
    @require_auth
    def list_conversations():
        ws_id, _role = _resolve_workspace(g.user["id"])
        if not ws_id:
            return jsonify({"error": "Access denied."}), 403
        return jsonify(db.list_conversations(ws_id, g.user["id"]))

    @app.route("/api/conversations", methods=["POST"])
    @require_auth
    def create_conversation():
        ws_id, _role = _resolve_workspace(g.user["id"])
        if not ws_id:
            return jsonify({"error": "Access denied."}), 403
        data = request.get_json(force=True, silent=True) or {}
        conv = db.create_conversation(
            ws_id,
            g.user["id"],
            title=data.get("title") or "New Conversation",
            document_ids=data.get("document_ids") or [],
        )
        return jsonify(conv), 201

    @app.route("/api/conversations/<conv_id>", methods=["GET"])
    @require_auth
    def get_conversation(conv_id: str):
        ws_id, _role = _resolve_workspace(g.user["id"])
        if not ws_id:
            return jsonify({"error": "Access denied."}), 403
        conv = db.get_conversation_messages(ws_id, conv_id, g.user["id"])
        if not conv:
            return jsonify({"error": "Conversation not found."}), 404
        return jsonify(conv)

    @app.route("/api/conversations/<conv_id>", methods=["DELETE"])
    @require_auth
    def delete_conversation(conv_id: str):
        ws_id, _role = _resolve_workspace(g.user["id"])
        if not ws_id:
            return jsonify({"error": "Access denied."}), 403
        if not db.delete_conversation(ws_id, conv_id, g.user["id"]):
            return jsonify({"error": "Conversation not found."}), 404
        return jsonify({"message": "Conversation deleted."})

    # ---------- RAG Query Endpoint ----------
    @app.route("/api/query", methods=["POST"])
    @require_auth
    def query_rag():
        ws_id, role = _resolve_workspace(g.user["id"])
        if not ws_id:
            return jsonify({"error": "Access denied."}), 403

        data = request.get_json(force=True, silent=True) or {}
        question = (data.get("question") or "").strip()
        if not question:
            return jsonify({"error": "Question cannot be empty."}), 400

        top_k = max(1, min(12, int(data.get("top_k", 4))))
        doc_ids = data.get("doc_ids") or None
        task_type = data.get("task_type") or "qa"
        if task_type not in ("qa", "summarize", "compare", "extract", "contract_audit"):
            task_type = "qa"
        conversation_id = data.get("conversation_id") or None

        history = []
        if conversation_id:
            conv = db.get_conversation_messages(ws_id, conversation_id, g.user["id"])
            if conv:
                history = [{"role": m["role"], "content": m["content"]} for m in conv["messages"][-6:]]
            else:
                conversation_id = None

        if not conversation_id:
            conv = db.create_conversation(ws_id, g.user["id"], title=question[:60], document_ids=doc_ids or [])
            conversation_id = conv["id"]

        chunks = db.get_chunks(ws_id, doc_ids=doc_ids, user_id=g.user["id"], role=role)
        result = rag.query(
            question=question,
            top_k=top_k,
            chunks=chunks,
            doc_ids=doc_ids,
            history=history,
            task_type=task_type,
        )

        # Persist conversation turns & analytics log
        db.add_message(conversation_id, "user", question)
        db.add_message(conversation_id, "assistant", result["answer"], citations=result["citations"], telemetry=result["telemetry"])
        db.log_query(ws_id, g.user["id"], conversation_id, question, result["telemetry"], task_type=task_type)

        result["conversation_id"] = conversation_id
        return jsonify(result)

    # ---------- Contract Insights & Business Intelligence ----------
    @app.route("/api/insights", methods=["GET"])
    @require_auth
    def insights():
        ws_id, role = _resolve_workspace(g.user["id"])
        if not ws_id:
            return jsonify({"error": "Access denied."}), 403
        docs = db.list_documents(ws_id, user_id=g.user["id"], role=role)
        chunks = db.get_chunks(ws_id, user_id=g.user["id"], role=role)
        if not chunks:
            return jsonify({
                "summary": "No documents indexed in this workspace yet.",
                "clauses": {},
                "conflicts": [],
                "extracted": {"dates": [], "percentages": [], "monetary_amounts": [], "durations_and_slas": []},
                "fully_scanned": True,
                "chunks_scanned": 0,
                "documents_scanned": 0,
            })
        summary_text, audit_data = analyze_contracts(chunks, total_workspace_chunks=len(chunks))
        _, extracted = rag._extract_structured(chunks)
        audit_data["summary"] = summary_text
        audit_data["extracted"] = extracted
        audit_data["documents_scanned"] = len(docs)
        return jsonify(audit_data)

    # ---------- Dashboard Analytics & Audit Logs ----------
    @app.route("/api/analytics", methods=["GET"])
    @require_auth
    def analytics():
        ws_id, _role = _resolve_workspace(g.user["id"])
        if not ws_id:
            return jsonify({"error": "Access denied."}), 403
        stats = db.get_dashboard_analytics(ws_id)
        stats["llm_provider"] = rag.get_configured_provider()
        return jsonify(stats)

    @app.route("/api/audit-logs", methods=["GET"])
    @require_auth
    def audit_logs():
        ws_id, role = _resolve_workspace(g.user["id"])
        if not ws_id:
            return jsonify({"error": "Access denied."}), 403
        limit = max(1, min(200, int(request.args.get("limit", 50))))
        return jsonify(db.get_audit_logs(ws_id, limit=limit))

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5002"))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
