"""
DocuMind — Persistent SQLite Storage, Auth, Workspaces & Audit Layer.
Provides real relational persistence for users, workspaces, membership roles (RBAC),
collections, documents, indexed chunks, conversations, messages, usage analytics,
and audit logs — with zero external database dependencies.
"""

import os
import json
import hmac
import time
import base64
import hashlib
import secrets
import sqlite3
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.environ.get("DOCUMIND_DB_PATH", os.path.join(BASE_DIR, "data", "documind.db"))
SECRET_KEY = os.environ.get("DOCUMIND_SECRET_KEY") or secrets.token_hex(32)


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


class Database:
    """Thread-safe SQLite helper with WAL mode and schema initialization."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        _ensure_parent_dir(db_path)
        self.init_schema()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workspaces (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (owner_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS workspace_members (
                    workspace_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'member', -- owner | admin | member | viewer
                    added_at TEXT NOT NULL,
                    PRIMARY KEY (workspace_id, user_id),
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS collections (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    created_by TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    collection_id TEXT,
                    uploaded_by TEXT,
                    filename TEXT NOT NULL,
                    stored_filename TEXT NOT NULL,
                    file_ext TEXT NOT NULL,
                    mime_type TEXT DEFAULT 'application/octet-stream',
                    file_size INTEGER NOT NULL DEFAULT 0,
                    content_hash TEXT NOT NULL,
                    page_count INTEGER NOT NULL DEFAULT 1,
                    word_count INTEGER NOT NULL DEFAULT 0,
                    char_count INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'processing', -- processing | indexed | failed
                    error_message TEXT,
                    visibility TEXT NOT NULL DEFAULT 'workspace', -- workspace | private | admins
                    metadata_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    indexed_at TEXT,
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE,
                    FOREIGN KEY (collection_id) REFERENCES collections(id) ON DELETE SET NULL
                );

                CREATE INDEX IF NOT EXISTS idx_docs_workspace ON documents(workspace_id);
                CREATE INDEX IF NOT EXISTS idx_docs_hash ON documents(workspace_id, content_hash);

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    workspace_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    page INTEGER NOT NULL DEFAULT 1,
                    section TEXT DEFAULT '',
                    text TEXT NOT NULL,
                    word_count INTEGER NOT NULL DEFAULT 0,
                    char_start INTEGER NOT NULL DEFAULT 0,
                    char_end INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE,
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_workspace ON chunks(workspace_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    document_ids_json TEXT DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_conv_ws_user ON conversations(workspace_id, user_id);

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL, -- user | assistant
                    content TEXT NOT NULL,
                    citations_json TEXT DEFAULT '[]',
                    telemetry_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id);

                CREATE TABLE IF NOT EXISTS query_logs (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    user_id TEXT,
                    conversation_id TEXT,
                    question TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    task_type TEXT NOT NULL DEFAULT 'qa',
                    chunks_retrieved INTEGER NOT NULL DEFAULT 0,
                    top_score REAL NOT NULL DEFAULT 0.0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    tokens_estimated INTEGER NOT NULL DEFAULT 0,
                    refused INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_qlogs_ws ON query_logs(workspace_id);

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT,
                    user_id TEXT,
                    user_email TEXT,
                    action TEXT NOT NULL,
                    resource_type TEXT NOT NULL,
                    resource_id TEXT,
                    details_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_audit_ws ON audit_logs(workspace_id);
                """
            )

    # ---------- Utility helpers ----------
    @staticmethod
    def now_iso() -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    @staticmethod
    def new_id(prefix: str = "") -> str:
        token = secrets.token_hex(8)
        return f"{prefix}_{token}" if prefix else token

    # ---------- Token helpers (HMAC-SHA256 stateless JWT-like tokens) ----------
    @staticmethod
    def create_token(user_id: str, email: str, expires_in: int = 86400 * 7) -> str:
        payload = {
            "sub": user_id,
            "email": email,
            "exp": int(time.time()) + expires_in,
        }
        header_b64 = base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode()).rstrip(b"=").decode()
        payload_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
        signing_input = f"{header_b64}.{payload_b64}".encode()
        sig = hmac.new(SECRET_KEY.encode(), signing_input, hashlib.sha256).digest()
        sig_b64 = base64.urlsafe_b64encode(sig).rstrip(b"=").decode()
        return f"{header_b64}.{payload_b64}.{sig_b64}"

    @staticmethod
    def verify_token(token: str) -> Optional[Dict[str, Any]]:
        if not token or token.count(".") != 2:
            return None
        try:
            header_b64, payload_b64, sig_b64 = token.split(".")
            signing_input = f"{header_b64}.{payload_b64}".encode()
            expected_sig = hmac.new(SECRET_KEY.encode(), signing_input, hashlib.sha256).digest()
            expected_b64 = base64.urlsafe_b64encode(expected_sig).rstrip(b"=").decode()
            if not hmac.compare_digest(sig_b64, expected_b64):
                return None
            padded = payload_b64 + "=" * (-len(payload_b64) % 4)
            payload = json.loads(base64.urlsafe_b64decode(padded.encode()).decode())
            if payload.get("exp", 0) < int(time.time()):
                return None
            return payload
        except Exception:
            return None

    # ---------- Auth & User Operations ----------
    def create_user(self, email: str, name: str, password: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        email_norm = email.strip().lower()
        user_id = self.new_id("usr")
        ws_id = self.new_id("ws")
        now = self.now_iso()
        pw_hash = generate_password_hash(password)
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO users (id, email, name, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, email_norm, name.strip() or email_norm.split("@")[0], pw_hash, now),
            )
            conn.execute(
                "INSERT INTO workspaces (id, name, owner_id, created_at) VALUES (?, ?, ?, ?)",
                (ws_id, f"{name.strip() or 'My'}'s Workspace", user_id, now),
            )
            conn.execute(
                "INSERT INTO workspace_members (workspace_id, user_id, role, added_at) VALUES (?, ?, ?, ?)",
                (ws_id, user_id, "owner", now),
            )
            col_id = self.new_id("col")
            conn.execute(
                "INSERT INTO collections (id, workspace_id, name, description, created_by, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (col_id, ws_id, "General", "Default workspace document collection", user_id, now),
            )
        user = {"id": user_id, "email": email_norm, "name": name.strip() or email_norm.split("@")[0], "created_at": now}
        workspace = {"id": ws_id, "name": f"{user['name']}'s Workspace", "owner_id": user_id, "role": "owner", "created_at": now}
        return user, workspace

    def authenticate_user(self, email: str, password: str) -> Optional[Dict[str, Any]]:
        email_norm = email.strip().lower()
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (email_norm,)).fetchone()
            if not row:
                return None
            if not check_password_hash(row["password_hash"], password):
                return None
            return {
                "id": row["id"],
                "email": row["email"],
                "name": row["name"],
                "created_at": row["created_at"],
            }

    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT id, email, name, created_at FROM users WHERE id = ?", (user_id,)).fetchone()
            return dict(row) if row else None

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT id, email, name, created_at FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
            return dict(row) if row else None

    # ---------- Workspace & RBAC Operations ----------
    def get_user_workspaces(self, user_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT w.id, w.name, w.owner_id, w.created_at, wm.role,
                       (SELECT COUNT(*) FROM documents d WHERE d.workspace_id = w.id) AS doc_count,
                       (SELECT COUNT(*) FROM workspace_members m WHERE m.workspace_id = w.id) AS member_count
                FROM workspaces w
                JOIN workspace_members wm ON w.id = wm.workspace_id
                WHERE wm.user_id = ?
                ORDER BY w.created_at ASC
                """,
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def create_workspace(self, name: str, owner_id: str) -> Dict[str, Any]:
        ws_id = self.new_id("ws")
        now = self.now_iso()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO workspaces (id, name, owner_id, created_at) VALUES (?, ?, ?, ?)",
                (ws_id, name.strip(), owner_id, now),
            )
            conn.execute(
                "INSERT INTO workspace_members (workspace_id, user_id, role, added_at) VALUES (?, ?, ?, ?)",
                (ws_id, owner_id, "owner", now),
            )
            col_id = self.new_id("col")
            conn.execute(
                "INSERT INTO collections (id, workspace_id, name, description, created_by, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (col_id, ws_id, "General", "Default collection", owner_id, now),
            )
        return {"id": ws_id, "name": name.strip(), "owner_id": owner_id, "role": "owner", "created_at": now, "doc_count": 0, "member_count": 1}

    def get_workspace_role(self, workspace_id: str, user_id: str) -> Optional[str]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT role FROM workspace_members WHERE workspace_id = ? AND user_id = ?",
                (workspace_id, user_id),
            ).fetchone()
            return row["role"] if row else None

    def get_workspace_members(self, workspace_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT u.id, u.email, u.name, wm.role, wm.added_at
                FROM workspace_members wm
                JOIN users u ON u.id = wm.user_id
                WHERE wm.workspace_id = ?
                ORDER BY wm.added_at ASC
                """,
                (workspace_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_workspace_member(self, workspace_id: str, email: str, role: str = "member") -> Tuple[bool, str]:
        if role not in ("admin", "member", "viewer"):
            return False, "Invalid role. Use admin, member, or viewer."
        with self.connect() as conn:
            user = conn.execute("SELECT id, email, name FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
            if not user:
                return False, "No registered user found with that email."
            conn.execute(
                """
                INSERT INTO workspace_members (workspace_id, user_id, role, added_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(workspace_id, user_id) DO UPDATE SET role = excluded.role
                """,
                (workspace_id, user["id"], role, self.now_iso()),
            )
            return True, f"Added {user['email']} as {role}."

    def remove_workspace_member(self, workspace_id: str, user_id: str) -> bool:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT role FROM workspace_members WHERE workspace_id = ? AND user_id = ?",
                (workspace_id, user_id),
            ).fetchone()
            if not row or row["role"] == "owner":
                return False
            conn.execute("DELETE FROM workspace_members WHERE workspace_id = ? AND user_id = ?", (workspace_id, user_id))
            return True

    # ---------- Collections ----------
    def list_collections(self, workspace_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, (SELECT COUNT(*) FROM documents d WHERE d.collection_id = c.id) AS doc_count
                FROM collections c
                WHERE c.workspace_id = ?
                ORDER BY c.created_at ASC
                """,
                (workspace_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def create_collection(self, workspace_id: str, name: str, description: str, user_id: str) -> Dict[str, Any]:
        col_id = self.new_id("col")
        now = self.now_iso()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO collections (id, workspace_id, name, description, created_by, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (col_id, workspace_id, name.strip(), description.strip(), user_id, now),
            )
        return {"id": col_id, "workspace_id": workspace_id, "name": name.strip(), "description": description.strip(), "created_by": user_id, "created_at": now, "doc_count": 0}

    def delete_collection(self, workspace_id: str, collection_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM collections WHERE id = ? AND workspace_id = ?", (collection_id, workspace_id))
            return cur.rowcount > 0

    # ---------- Audit Logs ----------
    def log_audit(
        self,
        workspace_id: Optional[str],
        user_id: Optional[str],
        user_email: Optional[str],
        action: str,
        resource_type: str,
        resource_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (id, workspace_id, user_id, user_email, action, resource_type, resource_id, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.new_id("aud"),
                    workspace_id,
                    user_id,
                    user_email,
                    action,
                    resource_type,
                    resource_id,
                    json.dumps(details or {}),
                    self.now_iso(),
                ),
            )

    def get_audit_logs(self, workspace_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_logs WHERE workspace_id = ? ORDER BY created_at DESC LIMIT ?",
                (workspace_id, limit),
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                try:
                    item["details"] = json.loads(item.pop("details_json") or "{}")
                except Exception:
                    item["details"] = {}
                out.append(item)
            return out

    # ---------- Document Permissions Filter ----------
    @staticmethod
    def can_view_document(doc: Dict[str, Any], user_id: Optional[str], role: Optional[str]) -> bool:
        vis = doc.get("visibility", "workspace")
        if vis == "workspace":
            return True
        if role in ("owner", "admin"):
            return True
        if vis == "private" and doc.get("uploaded_by") == user_id:
            return True
        return False

    # ---------- Documents & Chunks ----------
    def find_duplicate_document(self, workspace_id: str, content_hash: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT id, filename, created_at FROM documents WHERE workspace_id = ? AND content_hash = ? LIMIT 1",
                (workspace_id, content_hash),
            ).fetchone()
            return dict(row) if row else None

    def save_document(self, doc: Dict[str, Any], chunks: List[Dict[str, Any]]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, workspace_id, collection_id, uploaded_by, filename, stored_filename,
                    file_ext, mime_type, file_size, content_hash, page_count, word_count,
                    char_count, chunk_count, status, error_message, visibility, metadata_json,
                    created_at, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc["id"],
                    doc["workspace_id"],
                    doc.get("collection_id"),
                    doc.get("uploaded_by"),
                    doc["filename"],
                    doc["stored_filename"],
                    doc["file_ext"],
                    doc.get("mime_type", "application/octet-stream"),
                    doc.get("file_size", 0),
                    doc["content_hash"],
                    doc.get("page_count", 1),
                    doc.get("word_count", 0),
                    doc.get("char_count", 0),
                    len(chunks),
                    doc.get("status", "indexed"),
                    doc.get("error_message"),
                    doc.get("visibility", "workspace"),
                    json.dumps(doc.get("metadata", {})),
                    doc.get("created_at", self.now_iso()),
                    doc.get("indexed_at", self.now_iso()),
                ),
            )
            conn.executemany(
                """
                INSERT INTO chunks (
                    id, doc_id, workspace_id, chunk_index, source, page, section, text,
                    word_count, char_start, char_end
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.get("id") or self.new_id("chk"),
                        doc["id"],
                        doc["workspace_id"],
                        idx,
                        c["source"],
                        c.get("page", 1),
                        c.get("section", ""),
                        c["text"],
                        c.get("word_count", len(c["text"].split())),
                        c.get("char_start", 0),
                        c.get("char_end", len(c["text"])),
                    )
                    for idx, c in enumerate(chunks)
                ],
            )

    def replace_document_chunks(self, doc_id: str, workspace_id: str, chunks: List[Dict[str, Any]], meta_updates: Dict[str, Any]) -> None:
        now = self.now_iso()
        with self.connect() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                """
                INSERT INTO chunks (
                    id, doc_id, workspace_id, chunk_index, source, page, section, text,
                    word_count, char_start, char_end
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.get("id") or self.new_id("chk"),
                        doc_id,
                        workspace_id,
                        idx,
                        c["source"],
                        c.get("page", 1),
                        c.get("section", ""),
                        c["text"],
                        c.get("word_count", len(c["text"].split())),
                        c.get("char_start", 0),
                        c.get("char_end", len(c["text"])),
                    )
                    for idx, c in enumerate(chunks)
                ],
            )
            conn.execute(
                """
                UPDATE documents
                SET chunk_count = ?, page_count = ?, word_count = ?, char_count = ?,
                    status = 'indexed', error_message = NULL, indexed_at = ?
                WHERE id = ? AND workspace_id = ?
                """,
                (
                    len(chunks),
                    meta_updates.get("page_count", 1),
                    meta_updates.get("word_count", 0),
                    meta_updates.get("char_count", 0),
                    now,
                    doc_id,
                    workspace_id,
                ),
            )

    def list_documents(self, workspace_id: str, collection_id: Optional[str] = None, user_id: Optional[str] = None, role: Optional[str] = None) -> List[Dict[str, Any]]:
        query = """
            SELECT d.*, c.name AS collection_name
            FROM documents d
            LEFT JOIN collections c ON c.id = d.collection_id
            WHERE d.workspace_id = ?
        """
        params: List[Any] = [workspace_id]
        if collection_id:
            query += " AND d.collection_id = ?"
            params.append(collection_id)
        query += " ORDER BY d.created_at DESC"
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
            docs = []
            for r in rows:
                d = dict(r)
                try:
                    d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
                except Exception:
                    d["metadata"] = {}
                if user_id is None or self.can_view_document(d, user_id, role):
                    docs.append(d)
            return docs

    def get_document(self, workspace_id: str, doc_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT d.*, c.name AS collection_name
                FROM documents d
                LEFT JOIN collections c ON c.id = d.collection_id
                WHERE d.workspace_id = ? AND d.id = ?
                """,
                (workspace_id, doc_id),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            try:
                d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
            except Exception:
                d["metadata"] = {}
            return d

    def update_document(self, workspace_id: str, doc_id: str, collection_id: Optional[str] = None, visibility: Optional[str] = None) -> bool:
        updates = []
        params: List[Any] = []
        if collection_id is not None:
            updates.append("collection_id = ?")
            params.append(collection_id if collection_id else None)
        if visibility in ("workspace", "private", "admins"):
            updates.append("visibility = ?")
            params.append(visibility)
        if not updates:
            return False
        params.extend([doc_id, workspace_id])
        with self.connect() as conn:
            cur = conn.execute(f"UPDATE documents SET {', '.join(updates)} WHERE id = ? AND workspace_id = ?", params)
            return cur.rowcount > 0

    def delete_document(self, workspace_id: str, doc_id: str) -> Optional[Dict[str, Any]]:
        doc = self.get_document(workspace_id, doc_id)
        if not doc:
            return None
        with self.connect() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ? AND workspace_id = ?", (doc_id, workspace_id))
            conn.execute("DELETE FROM documents WHERE id = ? AND workspace_id = ?", (doc_id, workspace_id))
        return doc

    def get_chunks(self, workspace_id: str, doc_ids: Optional[List[str]] = None, user_id: Optional[str] = None, role: Optional[str] = None) -> List[Dict[str, Any]]:
        visible_ids = None
        if user_id is not None:
            docs = self.list_documents(workspace_id, user_id=user_id, role=role)
            visible_ids = {d["id"] for d in docs}
            if doc_ids:
                visible_ids = visible_ids.intersection(set(doc_ids))
            if not visible_ids:
                return []
            target_ids = list(visible_ids)
        elif doc_ids:
            target_ids = list(doc_ids)
        else:
            target_ids = None

        with self.connect() as conn:
            if target_ids is not None:
                placeholders = ",".join("?" for _ in target_ids)
                rows = conn.execute(
                    f"SELECT * FROM chunks WHERE workspace_id = ? AND doc_id IN ({placeholders}) ORDER BY doc_id, chunk_index ASC",
                    [workspace_id] + target_ids,
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chunks WHERE workspace_id = ? ORDER BY doc_id, chunk_index ASC",
                    (workspace_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    # ---------- Conversations & Messages ----------
    def create_conversation(self, workspace_id: str, user_id: str, title: str, document_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        cid = self.new_id("conv")
        now = self.now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, workspace_id, user_id, title, document_ids_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, workspace_id, user_id, title.strip()[:120] or "New Conversation", json.dumps(document_ids or []), now, now),
            )
        return {
            "id": cid,
            "workspace_id": workspace_id,
            "user_id": user_id,
            "title": title.strip()[:120] or "New Conversation",
            "document_ids": document_ids or [],
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
        }

    def list_conversations(self, workspace_id: str, user_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count
                FROM conversations c
                WHERE c.workspace_id = ? AND c.user_id = ?
                ORDER BY c.updated_at DESC
                """,
                (workspace_id, user_id),
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                try:
                    item["document_ids"] = json.loads(item.pop("document_ids_json") or "[]")
                except Exception:
                    item["document_ids"] = []
                out.append(item)
            return out

    def get_conversation_messages(self, workspace_id: str, conversation_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            conv = conn.execute(
                "SELECT * FROM conversations WHERE id = ? AND workspace_id = ? AND user_id = ?",
                (conversation_id, workspace_id, user_id),
            ).fetchone()
            if not conv:
                return None
            msgs = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()
            result = dict(conv)
            try:
                result["document_ids"] = json.loads(result.pop("document_ids_json") or "[]")
            except Exception:
                result["document_ids"] = []
            parsed_msgs = []
            for m in msgs:
                pm = dict(m)
                try:
                    pm["citations"] = json.loads(pm.pop("citations_json") or "[]")
                except Exception:
                    pm["citations"] = []
                try:
                    pm["telemetry"] = json.loads(pm.pop("telemetry_json") or "{}")
                except Exception:
                    pm["telemetry"] = {}
                parsed_msgs.append(pm)
            result["messages"] = parsed_msgs
            return result

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        mid = self.new_id("msg")
        now = self.now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (id, conversation_id, role, content, citations_json, telemetry_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (mid, conversation_id, role, content, json.dumps(citations or []), json.dumps(telemetry or {}), now),
            )
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
        return {"id": mid, "conversation_id": conversation_id, "role": role, "content": content, "citations": citations or [], "telemetry": telemetry or {}, "created_at": now}

    def delete_conversation(self, workspace_id: str, conversation_id: str, user_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE id = ? AND workspace_id = ? AND user_id = ?",
                (conversation_id, workspace_id, user_id),
            )
            return cur.rowcount > 0

    # ---------- Usage Logging & Analytics ----------
    def log_query(
        self,
        workspace_id: str,
        user_id: Optional[str],
        conversation_id: Optional[str],
        question: str,
        telemetry: Dict[str, Any],
        task_type: str = "qa",
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO query_logs (
                    id, workspace_id, user_id, conversation_id, question, mode, task_type,
                    chunks_retrieved, top_score, latency_ms, tokens_estimated, refused, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.new_id("ql"),
                    workspace_id,
                    user_id,
                    conversation_id,
                    question[:500],
                    telemetry.get("mode", "hybrid_extractive"),
                    task_type,
                    int(telemetry.get("chunks_retrieved", 0)),
                    float(telemetry.get("rerank_score", telemetry.get("top_score", 0.0))),
                    float(telemetry.get("latency_ms", 0.0)),
                    int(telemetry.get("tokens_estimated", 0)),
                    1 if telemetry.get("mode") == "grounded_refusal" else 0,
                    self.now_iso(),
                ),
            )

    def get_dashboard_analytics(self, workspace_id: str) -> Dict[str, Any]:
        with self.connect() as conn:
            doc_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_documents,
                    SUM(CASE WHEN status = 'indexed' THEN 1 ELSE 0 END) AS indexed_documents,
                    SUM(CASE WHEN status = 'processing' THEN 1 ELSE 0 END) AS processing_documents,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed_documents,
                    COALESCE(SUM(file_size), 0) AS storage_bytes,
                    COALESCE(SUM(word_count), 0) AS total_words,
                    COALESCE(SUM(chunk_count), 0) AS total_chunks,
                    COALESCE(SUM(page_count), 0) AS total_pages
                FROM documents WHERE workspace_id = ?
                """,
                (workspace_id,),
            ).fetchone()

            conv_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM conversations WHERE workspace_id = ?", (workspace_id,)
            ).fetchone()["cnt"]

            query_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_queries,
                    COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
                    COALESCE(AVG(CASE WHEN refused = 0 THEN top_score END), 0) AS avg_top_score,
                    COALESCE(SUM(tokens_estimated), 0) AS total_tokens,
                    COALESCE(SUM(refused), 0) AS refusal_count,
                    COALESCE(AVG(chunks_retrieved), 0) AS avg_chunks_retrieved
                FROM query_logs WHERE workspace_id = ?
                """,
                (workspace_id,),
            ).fetchone()

            by_type = conn.execute(
                "SELECT file_ext, COUNT(*) AS count, COALESCE(SUM(file_size), 0) AS bytes FROM documents WHERE workspace_id = ? GROUP BY file_ext",
                (workspace_id,),
            ).fetchall()

            by_mode = conn.execute(
                "SELECT mode, COUNT(*) AS count FROM query_logs WHERE workspace_id = ? GROUP BY mode",
                (workspace_id,),
            ).fetchall()

            recent_queries = conn.execute(
                "SELECT question, mode, task_type, top_score, latency_ms, refused, created_at FROM query_logs WHERE workspace_id = ? ORDER BY created_at DESC LIMIT 8",
                (workspace_id,),
            ).fetchall()

            recent_activity = self.get_audit_logs(workspace_id, limit=12)

            return {
                "documents": {
                    "total": doc_stats["total_documents"] or 0,
                    "indexed": doc_stats["indexed_documents"] or 0,
                    "processing": doc_stats["processing_documents"] or 0,
                    "failed": doc_stats["failed_documents"] or 0,
                    "storage_bytes": doc_stats["storage_bytes"] or 0,
                    "total_words": doc_stats["total_words"] or 0,
                    "total_chunks": doc_stats["total_chunks"] or 0,
                    "total_pages": doc_stats["total_pages"] or 0,
                    "by_type": [dict(r) for r in by_type],
                },
                "conversations": {"total": conv_count},
                "ai_usage": {
                    "total_queries": query_stats["total_queries"] or 0,
                    "avg_latency_ms": round(float(query_stats["avg_latency_ms"] or 0), 2),
                    "avg_top_score": round(float(query_stats["avg_top_score"] or 0), 3),
                    "total_tokens": int(query_stats["total_tokens"] or 0),
                    "refusal_count": int(query_stats["refusal_count"] or 0),
                    "avg_chunks_retrieved": round(float(query_stats["avg_chunks_retrieved"] or 0), 2),
                    "by_mode": [dict(r) for r in by_mode],
                },
                "recent_queries": [dict(r) for r in recent_queries],
                "recent_activity": recent_activity,
            }
