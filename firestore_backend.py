"""
DocuMind — Complete Firebase Firestore Persistence Adapter & SQLite Migrator.

Implements full method parity with database.Database so every Flask endpoint
in app.py works identically with either SQLite or Firestore (no silent mixed DB).

Free-Tier Architecture Notes (Verified):
- Cloud Firestore Spark (FREE, no billing required):
    1 GiB stored data | 50,000 reads/day | 20,000 writes/day | 20,000 deletes/day | 10 GiB/mo egress
- Firebase Cloud Storage:
    Requires Blaze pay-as-you-go billing account -> NOT enabled here to guarantee $0 cost.
    Original binary uploads remain on local storage (ephemeral on Render Free), while Firestore
    persists all relational/app data and extracted text chunks.
"""

import os
import json
import sqlite3
from typing import Any, Dict, List, Optional, Tuple
from werkzeug.security import generate_password_hash, check_password_hash

from database import Database

try:
    import firebase_admin
    from firebase_admin import credentials, firestore as fb_firestore
    FIREBASE_AVAILABLE = True
except ImportError:
    firebase_admin = None
    credentials = None
    fb_firestore = None
    FIREBASE_AVAILABLE = False


def init_firestore_client(credentials_json: Optional[str] = None, credentials_path: Optional[str] = None):
    """Initializes and returns a Firestore client from backend-only credentials."""
    if not FIREBASE_AVAILABLE:
        raise RuntimeError("firebase-admin is not installed. Run: pip install firebase-admin")
    if not firebase_admin._apps:
        raw_json = credentials_json or os.environ.get("FIREBASE_CREDENTIALS_JSON")
        cred_path = credentials_path or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        if raw_json:
            cred = credentials.Certificate(json.loads(raw_json))
        elif cred_path and os.path.exists(cred_path):
            cred = credentials.Certificate(cred_path)
        else:
            raise RuntimeError(
                "Missing Firebase credentials. Set FIREBASE_CREDENTIALS_JSON or GOOGLE_APPLICATION_CREDENTIALS."
            )
        firebase_admin.initialize_app(cred)
    return fb_firestore.client()


class FirestoreDatabase:
    """Complete drop-in Firestore adapter matching database.Database for all app.py routes."""

    def __init__(self, client: Any):
        self.client = client

    now_iso = staticmethod(Database.now_iso)
    new_id = staticmethod(Database.new_id)
    create_token = staticmethod(Database.create_token)
    verify_token = staticmethod(Database.verify_token)
    can_view_document = staticmethod(Database.can_view_document)

    def _col(self, name: str):
        return self.client.collection(name)

    def _batch_delete(self, doc_refs: List[Any]) -> None:
        for i in range(0, len(doc_refs), 400):
            batch = self.client.batch()
            for ref in doc_refs[i : i + 400]:
                batch.delete(ref)
            batch.commit()

    # ---------- Auth & Users ----------
    def create_user(self, email: str, name: str, password: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        email_norm = email.strip().lower()
        if self.get_user_by_email(email_norm):
            raise ValueError("An account with this email already exists.")
        user_id = self.new_id("usr")
        ws_id = self.new_id("ws")
        col_id = self.new_id("col")
        now = self.now_iso()
        display = name.strip() or email_norm.split("@")[0]

        user_doc = {
            "id": user_id,
            "email": email_norm,
            "name": display,
            "password_hash": generate_password_hash(password),
            "created_at": now,
        }
        ws_doc = {"id": ws_id, "name": f"{display}'s Workspace", "owner_id": user_id, "created_at": now}
        mem_doc = {"workspace_id": ws_id, "user_id": user_id, "role": "owner", "added_at": now}
        col_doc = {
            "id": col_id,
            "workspace_id": ws_id,
            "name": "General",
            "description": "Default workspace document collection",
            "created_by": user_id,
            "created_at": now,
        }
        batch = self.client.batch()
        batch.set(self._col("users").document(user_id), user_doc)
        batch.set(self._col("workspaces").document(ws_id), ws_doc)
        batch.set(self._col("workspace_members").document(f"{ws_id}__{user_id}"), mem_doc)
        batch.set(self._col("collections").document(col_id), col_doc)
        batch.commit()

        user_public = {k: v for k, v in user_doc.items() if k != "password_hash"}
        return user_public, {**ws_doc, "role": "owner", "doc_count": 0, "member_count": 1}

    def authenticate_user(self, email: str, password: str) -> Optional[Dict[str, Any]]:
        email_norm = email.strip().lower()
        docs = list(self._col("users").where("email", "==", email_norm).limit(1).stream())
        if not docs:
            return None
        data = docs[0].to_dict()
        if not check_password_hash(data.get("password_hash", ""), password):
            return None
        return {k: v for k, v in data.items() if k != "password_hash"}

    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        snap = self._col("users").document(user_id).get()
        if not snap.exists:
            return None
        data = snap.to_dict()
        return {k: v for k, v in data.items() if k != "password_hash"}

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        email_norm = email.strip().lower()
        docs = list(self._col("users").where("email", "==", email_norm).limit(1).stream())
        if not docs:
            return None
        data = docs[0].to_dict()
        return {k: v for k, v in data.items() if k != "password_hash"}

    # ---------- Workspaces & RBAC ----------
    def get_user_workspaces(self, user_id: str) -> List[Dict[str, Any]]:
        memberships = list(self._col("workspace_members").where("user_id", "==", user_id).stream())
        out = []
        for m in memberships:
            md = m.to_dict()
            ws_id = md["workspace_id"]
            ws_snap = self._col("workspaces").document(ws_id).get()
            if not ws_snap.exists:
                continue
            ws = ws_snap.to_dict()
            ws["role"] = md["role"]
            ws["doc_count"] = len(list(self._col("documents").where("workspace_id", "==", ws_id).stream()))
            ws["member_count"] = len(list(self._col("workspace_members").where("workspace_id", "==", ws_id).stream()))
            out.append(ws)
        return sorted(out, key=lambda w: w.get("created_at", ""))

    def create_workspace(self, name: str, owner_id: str) -> Dict[str, Any]:
        ws_id = self.new_id("ws")
        col_id = self.new_id("col")
        now = self.now_iso()
        ws_doc = {"id": ws_id, "name": name.strip(), "owner_id": owner_id, "created_at": now}
        batch = self.client.batch()
        batch.set(self._col("workspaces").document(ws_id), ws_doc)
        batch.set(
            self._col("workspace_members").document(f"{ws_id}__{owner_id}"),
            {"workspace_id": ws_id, "user_id": owner_id, "role": "owner", "added_at": now},
        )
        batch.set(
            self._col("collections").document(col_id),
            {"id": col_id, "workspace_id": ws_id, "name": "General", "description": "Default collection", "created_by": owner_id, "created_at": now},
        )
        batch.commit()
        return {**ws_doc, "role": "owner", "doc_count": 0, "member_count": 1}

    def get_workspace_role(self, workspace_id: str, user_id: str) -> Optional[str]:
        snap = self._col("workspace_members").document(f"{workspace_id}__{user_id}").get()
        return snap.to_dict().get("role") if snap.exists else None

    def get_workspace_members(self, workspace_id: str) -> List[Dict[str, Any]]:
        rows = [s.to_dict() for s in self._col("workspace_members").where("workspace_id", "==", workspace_id).stream()]
        out = []
        for r in rows:
            u = self.get_user_by_id(r["user_id"])
            if u:
                out.append({"id": u["id"], "email": u["email"], "name": u["name"], "role": r["role"], "added_at": r.get("added_at", "")})
        return sorted(out, key=lambda x: x.get("added_at", ""))

    def add_workspace_member(self, workspace_id: str, email: str, role: str = "member") -> Tuple[bool, str]:
        if role not in ("admin", "member", "viewer"):
            return False, "Invalid role. Use admin, member, or viewer."
        user = self.get_user_by_email(email)
        if not user:
            return False, "No registered user found with that email."
        self._col("workspace_members").document(f"{workspace_id}__{user['id']}").set(
            {"workspace_id": workspace_id, "user_id": user["id"], "role": role, "added_at": self.now_iso()},
            merge=True,
        )
        return True, f"Added {user['email']} as {role}."

    def remove_workspace_member(self, workspace_id: str, user_id: str) -> bool:
        ref = self._col("workspace_members").document(f"{workspace_id}__{user_id}")
        snap = ref.get()
        if not snap.exists or snap.to_dict().get("role") == "owner":
            return False
        ref.delete()
        return True

    # ---------- Collections ----------
    def list_collections(self, workspace_id: str) -> List[Dict[str, Any]]:
        cols = [s.to_dict() for s in self._col("collections").where("workspace_id", "==", workspace_id).stream()]
        docs = [s.to_dict() for s in self._col("documents").where("workspace_id", "==", workspace_id).stream()]
        counts: Dict[str, int] = {}
        for d in docs:
            cid = d.get("collection_id")
            if cid:
                counts[cid] = counts.get(cid, 0) + 1
        for c in cols:
            c["doc_count"] = counts.get(c["id"], 0)
        return sorted(cols, key=lambda c: c.get("created_at", ""))

    def create_collection(self, workspace_id: str, name: str, description: str, user_id: str) -> Dict[str, Any]:
        col_id = self.new_id("col")
        now = self.now_iso()
        rec = {
            "id": col_id,
            "workspace_id": workspace_id,
            "name": name.strip(),
            "description": description.strip(),
            "created_by": user_id,
            "created_at": now,
        }
        self._col("collections").document(col_id).set(rec)
        return {**rec, "doc_count": 0}

    def delete_collection(self, workspace_id: str, collection_id: str) -> bool:
        ref = self._col("collections").document(collection_id)
        snap = ref.get()
        if not snap.exists or snap.to_dict().get("workspace_id") != workspace_id:
            return False
        # Clear dangling collection_id references on documents
        for ds in self._col("documents").where("workspace_id", "==", workspace_id).stream():
            if ds.to_dict().get("collection_id") == collection_id:
                ds.reference.set({"collection_id": None}, merge=True)
        ref.delete()
        return True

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
        aid = self.new_id("aud")
        self._col("audit_logs").document(aid).set({
            "id": aid,
            "workspace_id": workspace_id,
            "user_id": user_id,
            "user_email": user_email,
            "action": action,
            "resource_type": resource_type,
            "resource_id": resource_id,
            "details": details or {},
            "created_at": self.now_iso(),
        })

    def get_audit_logs(self, workspace_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        rows = [s.to_dict() for s in self._col("audit_logs").where("workspace_id", "==", workspace_id).stream()]
        rows.sort(key=lambda r: r.get("created_at", ""), reverse=True)
        return rows[:limit]

    # ---------- Documents & Chunks ----------
    def find_duplicate_document(self, workspace_id: str, content_hash: str) -> Optional[Dict[str, Any]]:
        for s in self._col("documents").where("workspace_id", "==", workspace_id).stream():
            d = s.to_dict()
            if d.get("content_hash") == content_hash:
                return {"id": d["id"], "filename": d["filename"], "created_at": d.get("created_at", "")}
        return None

    def save_document(self, doc: Dict[str, Any], chunks: List[Dict[str, Any]]) -> None:
        batch = self.client.batch()
        record = dict(doc)
        record["chunk_count"] = len(chunks)
        batch.set(self._col("documents").document(doc["id"]), record)
        for idx, c in enumerate(chunks):
            cid = c.get("id") or self.new_id("chk")
            batch.set(
                self._col("chunks").document(cid),
                {**c, "id": cid, "doc_id": doc["id"], "workspace_id": doc["workspace_id"], "chunk_index": idx},
            )
        batch.commit()

    def replace_document_chunks(
        self,
        doc_id: str,
        workspace_id: str,
        chunks: List[Dict[str, Any]],
        meta_updates: Dict[str, Any],
    ) -> None:
        old_refs = [
            s.reference for s in self._col("chunks").where("doc_id", "==", doc_id).stream()
            if s.to_dict().get("workspace_id") == workspace_id
        ]
        if old_refs:
            self._batch_delete(old_refs)
        batch = self.client.batch()
        for idx, c in enumerate(chunks):
            cid = c.get("id") or self.new_id("chk")
            batch.set(
                self._col("chunks").document(cid),
                {**c, "id": cid, "doc_id": doc_id, "workspace_id": workspace_id, "chunk_index": idx},
            )
        batch.set(
            self._col("documents").document(doc_id),
            {
                "chunk_count": len(chunks),
                "page_count": meta_updates.get("page_count", 1),
                "word_count": meta_updates.get("word_count", 0),
                "char_count": meta_updates.get("char_count", 0),
                "status": "indexed",
                "error_message": None,
                "indexed_at": self.now_iso(),
            },
            merge=True,
        )
        batch.commit()

    def list_documents(
        self,
        workspace_id: str,
        collection_id: Optional[str] = None,
        user_id: Optional[str] = None,
        role: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        col_names = {
            c["id"]: c.get("name")
            for c in [s.to_dict() for s in self._col("collections").where("workspace_id", "==", workspace_id).stream()]
        }
        docs = [s.to_dict() for s in self._col("documents").where("workspace_id", "==", workspace_id).stream()]
        if collection_id:
            docs = [d for d in docs if d.get("collection_id") == collection_id]
        for d in docs:
            d["collection_name"] = col_names.get(d.get("collection_id"))
        if user_id is not None:
            docs = [d for d in docs if self.can_view_document(d, user_id, role)]
        return sorted(docs, key=lambda d: d.get("created_at", ""), reverse=True)

    def get_document(self, workspace_id: str, doc_id: str) -> Optional[Dict[str, Any]]:
        snap = self._col("documents").document(doc_id).get()
        if not snap.exists:
            return None
        d = snap.to_dict()
        if d.get("workspace_id") != workspace_id:
            return None
        if d.get("collection_id"):
            cs = self._col("collections").document(d["collection_id"]).get()
            d["collection_name"] = cs.to_dict().get("name") if cs.exists else None
        else:
            d["collection_name"] = None
        return d

    def update_document(
        self,
        workspace_id: str,
        doc_id: str,
        collection_id: Optional[str] = None,
        visibility: Optional[str] = None,
    ) -> bool:
        ref = self._col("documents").document(doc_id)
        snap = ref.get()
        if not snap.exists or snap.to_dict().get("workspace_id") != workspace_id:
            return False
        updates: Dict[str, Any] = {}
        if collection_id is not None:
            updates["collection_id"] = collection_id or None
        if visibility in ("workspace", "private", "admins"):
            updates["visibility"] = visibility
        if not updates:
            return False
        ref.set(updates, merge=True)
        return True

    def delete_document(self, workspace_id: str, doc_id: str) -> Optional[Dict[str, Any]]:
        doc = self.get_document(workspace_id, doc_id)
        if not doc:
            return None
        chunk_refs = [
            s.reference for s in self._col("chunks").where("doc_id", "==", doc_id).stream()
            if s.to_dict().get("workspace_id") == workspace_id
        ]
        if chunk_refs:
            self._batch_delete(chunk_refs)
        self._col("documents").document(doc_id).delete()
        return doc

    def get_chunks(
        self,
        workspace_id: str,
        doc_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        role: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        allowed = None
        if user_id is not None:
            allowed = {d["id"] for d in self.list_documents(workspace_id, user_id=user_id, role=role)}
            if doc_ids:
                allowed &= set(doc_ids)
        elif doc_ids:
            allowed = set(doc_ids)
        rows = [s.to_dict() for s in self._col("chunks").where("workspace_id", "==", workspace_id).stream()]
        if allowed is not None:
            rows = [r for r in rows if r.get("doc_id") in allowed]
        return sorted(rows, key=lambda r: (r.get("doc_id", ""), r.get("chunk_index", 0)))

    # ---------- Conversations & Messages ----------
    def create_conversation(
        self,
        workspace_id: str,
        user_id: str,
        title: str,
        document_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        cid = self.new_id("conv")
        now = self.now_iso()
        rec = {
            "id": cid,
            "workspace_id": workspace_id,
            "user_id": user_id,
            "title": (title or "New Conversation").strip()[:120] or "New Conversation",
            "document_ids": list(document_ids or []),
            "created_at": now,
            "updated_at": now,
        }
        self._col("conversations").document(cid).set(rec)
        return {**rec, "message_count": 0}

    def list_conversations(self, workspace_id: str, user_id: str) -> List[Dict[str, Any]]:
        convs = [
            s.to_dict() for s in self._col("conversations").where("workspace_id", "==", workspace_id).stream()
            if s.to_dict().get("user_id") == user_id
        ]
        for c in convs:
            msgs = list(self._col("messages").where("conversation_id", "==", c["id"]).stream())
            c["message_count"] = len(msgs)
        return sorted(convs, key=lambda c: c.get("updated_at", ""), reverse=True)

    def get_conversation_messages(self, workspace_id: str, conversation_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        snap = self._col("conversations").document(conversation_id).get()
        if not snap.exists:
            return None
        conv = snap.to_dict()
        if conv.get("workspace_id") != workspace_id or conv.get("user_id") != user_id:
            return None
        msgs = [s.to_dict() for s in self._col("messages").where("conversation_id", "==", conversation_id).stream()]
        msgs.sort(key=lambda m: m.get("created_at", ""))
        conv["messages"] = msgs
        return conv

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
        rec = {
            "id": mid,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "citations": list(citations or []),
            "telemetry": dict(telemetry or {}),
            "created_at": now,
        }
        batch = self.client.batch()
        batch.set(self._col("messages").document(mid), rec)
        batch.set(self._col("conversations").document(conversation_id), {"updated_at": now}, merge=True)
        batch.commit()
        return rec

    def delete_conversation(self, workspace_id: str, conversation_id: str, user_id: str) -> bool:
        ref = self._col("conversations").document(conversation_id)
        snap = ref.get()
        if not snap.exists:
            return False
        conv = snap.to_dict()
        if conv.get("workspace_id") != workspace_id or conv.get("user_id") != user_id:
            return False
        msg_refs = [s.reference for s in self._col("messages").where("conversation_id", "==", conversation_id).stream()]
        if msg_refs:
            self._batch_delete(msg_refs)
        ref.delete()
        return True

    # ---------- Query Logging & Analytics ----------
    def log_query(
        self,
        workspace_id: str,
        user_id: Optional[str],
        conversation_id: Optional[str],
        question: str,
        telemetry: Dict[str, Any],
        task_type: str = "qa",
    ) -> None:
        qid = self.new_id("ql")
        self._col("query_logs").document(qid).set({
            "id": qid,
            "workspace_id": workspace_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "question": question[:500],
            "mode": telemetry.get("mode", "hybrid_extractive"),
            "task_type": task_type,
            "chunks_retrieved": int(telemetry.get("chunks_retrieved", 0)),
            "top_score": float(telemetry.get("rerank_score", telemetry.get("top_score", 0.0))),
            "latency_ms": float(telemetry.get("latency_ms", 0.0)),
            "tokens_estimated": int(telemetry.get("tokens_estimated", 0)),
            "refused": 1 if telemetry.get("mode") == "grounded_refusal" else 0,
            "created_at": self.now_iso(),
        })

    def get_dashboard_analytics(self, workspace_id: str) -> Dict[str, Any]:
        docs = [s.to_dict() for s in self._col("documents").where("workspace_id", "==", workspace_id).stream()]
        convs = list(self._col("conversations").where("workspace_id", "==", workspace_id).stream())
        qlogs = [s.to_dict() for s in self._col("query_logs").where("workspace_id", "==", workspace_id).stream()]
        qlogs.sort(key=lambda r: r.get("created_at", ""), reverse=True)

        by_type_map: Dict[str, Dict[str, Any]] = {}
        for d in docs:
            ext = d.get("file_ext", "")
            entry = by_type_map.setdefault(ext, {"file_ext": ext, "count": 0, "bytes": 0})
            entry["count"] += 1
            entry["bytes"] += int(d.get("file_size", 0))

        by_mode_map: Dict[str, int] = {}
        for q in qlogs:
            m = q.get("mode", "unknown")
            by_mode_map[m] = by_mode_map.get(m, 0) + 1

        non_refused = [float(q.get("top_score", 0.0)) for q in qlogs if not q.get("refused")]
        n_q = len(qlogs)

        return {
            "documents": {
                "total": len(docs),
                "indexed": sum(1 for d in docs if d.get("status") == "indexed"),
                "processing": sum(1 for d in docs if d.get("status") == "processing"),
                "failed": sum(1 for d in docs if d.get("status") == "failed"),
                "storage_bytes": sum(int(d.get("file_size", 0)) for d in docs),
                "total_words": sum(int(d.get("word_count", 0)) for d in docs),
                "total_chunks": sum(int(d.get("chunk_count", 0)) for d in docs),
                "total_pages": sum(int(d.get("page_count", 0)) for d in docs),
                "by_type": list(by_type_map.values()),
            },
            "conversations": {"total": len(convs)},
            "ai_usage": {
                "total_queries": n_q,
                "avg_latency_ms": round(sum(float(q.get("latency_ms", 0.0)) for q in qlogs) / n_q, 2) if n_q else 0.0,
                "avg_top_score": round(sum(non_refused) / len(non_refused), 3) if non_refused else 0.0,
                "total_tokens": sum(int(q.get("tokens_estimated", 0)) for q in qlogs),
                "refusal_count": sum(1 for q in qlogs if q.get("refused")),
                "avg_chunks_retrieved": round(sum(int(q.get("chunks_retrieved", 0)) for q in qlogs) / n_q, 2) if n_q else 0.0,
                "by_mode": [{"mode": k, "count": v} for k, v in by_mode_map.items()],
            },
            "recent_queries": qlogs[:8],
            "recent_activity": self.get_audit_logs(workspace_id, limit=12),
        }


def migrate_sqlite_to_firestore(
    sqlite_path: str,
    firestore_client: Any,
    dry_run: bool = True,
) -> Dict[str, Any]:
    """
    Non-destructive, idempotent migration helper from SQLite to Firestore.
    Never modifies or deletes the source SQLite database.
    Uses deterministic document IDs so re-running never creates duplicate records.
    """
    if not os.path.exists(sqlite_path):
        raise FileNotFoundError(f"SQLite source database not found: {sqlite_path}")

    tables = [
        ("users", "id"),
        ("workspaces", "id"),
        ("workspace_members", None),
        ("collections", "id"),
        ("documents", "id"),
        ("chunks", "id"),
        ("conversations", "id"),
        ("messages", "id"),
        ("query_logs", "id"),
        ("audit_logs", "id"),
    ]
    report: Dict[str, Any] = {"dry_run": dry_run, "source": sqlite_path, "tables": {}, "total_records": 0}
    conn = sqlite3.connect(sqlite_path)
    conn.row_factory = sqlite3.Row
    try:
        for table, pk in tables:
            exists = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone()
            if not exists:
                report["tables"][table] = {"found": 0, "migrated": 0}
                continue
            rows = [dict(r) for r in conn.execute(f"SELECT * FROM {table}").fetchall()]
            migrated = 0
            if not dry_run and rows:
                col_ref = firestore_client.collection(table)
                for row in rows:
                    doc_id = row[pk] if pk else f"{row['workspace_id']}__{row['user_id']}"
                    for json_col in ("metadata_json", "details_json", "telemetry_json", "citations_json", "document_ids_json"):
                        if json_col in row:
                            clean_key = json_col[:-5]
                            try:
                                row[clean_key] = json.loads(
                                    row.pop(json_col) or ("[]" if json_col in ("citations_json", "document_ids_json") else "{}")
                                )
                            except Exception:
                                row[clean_key] = [] if json_col in ("citations_json", "document_ids_json") else {}
                    col_ref.document(str(doc_id)).set(row, merge=True)
                    migrated += 1
            report["tables"][table] = {"found": len(rows), "migrated": migrated}
            report["total_records"] += len(rows)
    finally:
        conn.close()
    return report
