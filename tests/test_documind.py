"""
Unit & End-to-End Integration Tests for DocuMind v3.
Runs with either `python -m unittest tests/test_documind.py -v` or `pytest`.
Covers chunking, hybrid BM25+TF-IDF retrieval, hallucination guardrails, auth,
workspaces, RBAC, DOCX/TXT upload, duplicate detection, preview, re-indexing,
summarization, comparison, extraction, conversations, deletion, analytics, and audit logs.
"""

import io
import os
import sys
import shutil
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_engine import RAGEngine
from app import create_app

SAMPLE_CONTRACT_TEXT = """
CLOUD SERVICE LEVEL AGREEMENT (SLA)
Effective Date: March 1, 2025
Provider: Quantum Cloud Infrastructure Ltd.
Client: Horizon Digital Corporation

SECTION 1: SERVICE AVAILABILITY & MAINTENANCE
1.1 Uptime Guarantee: Provider commits to 99.95% monthly service availability for core compute instances.
1.2 Scheduled Maintenance: Planned downtime must occur on Sundays between 02:00 UTC and 04:00 UTC with at least 72 hours advance notice.

SECTION 2: SERVICE CREDITS & REMEDIES
2.1 Tier 1 Outage: If uptime is between 99.0% and 99.9%, Client receives a 15% billing credit.
2.2 Tier 2 Outage: If uptime drops below 95.0%, Client is entitled to a 50% service credit for the affected calendar month.

SECTION 3: LIABILITY & TERMINATION
3.1 Penalty for Delay: In case of delayed deployment exceeding 14 business days, Provider pays a 2.0% penalty fee per week, capped at 20% aggregate liability.
3.2 Governing Law: This agreement shall be governed under the laws of New York State.
"""

SAMPLE_CONTRACT_V2 = """
VENDOR AGREEMENT V2.0
Effective Date: July 15, 2025

SECTION 1: SERVICE AVAILABILITY
Provider guarantees 99.99% monthly uptime with a maximum aggregate penalty liability of $500,000 and 15% credit for outages below 99.5%.
"""


class TestRAGEngineUnit(unittest.TestCase):
    def test_document_chunking(self):
        engine = RAGEngine(chunk_size=50, overlap=10)
        chunks_count = engine.add_document(SAMPLE_CONTRACT_TEXT, source_name="sla_test.pdf")
        self.assertGreaterEqual(chunks_count, 2)
        self.assertEqual(len(engine.chunks), chunks_count)
        self.assertEqual(engine.chunks[0]["source"], "sla_test.pdf")

    def test_relevant_query_retrieval_and_citation(self):
        engine = RAGEngine(chunk_size=100, overlap=20)
        engine.add_document(SAMPLE_CONTRACT_TEXT, source_name="sla_contract.pdf")
        res = engine.query("What service credits apply if uptime drops below 95%?")
        self.assertIn("answer", res)
        self.assertIn("50%", res["answer"])
        self.assertGreater(len(res["citations"]), 0)
        self.assertEqual(res["citations"][0]["source"], "sla_contract.pdf")
        self.assertGreater(res["telemetry"]["chunks_retrieved"], 0)
        self.assertGreaterEqual(res["telemetry"]["latency_ms"], 0)

    def test_hallucination_guardrail_refusal(self):
        engine = RAGEngine(chunk_size=100, overlap=20, similarity_threshold=0.15)
        engine.add_document(SAMPLE_CONTRACT_TEXT, source_name="sla_contract.pdf")
        res = engine.query("What is the recipe for chocolate chip cookies?")
        self.assertIn("do not contain sufficient verified information", res["answer"].lower())
        self.assertEqual(len(res["citations"]), 0)
        self.assertEqual(res["telemetry"]["mode"], "grounded_refusal")


class TestDocuMindFullJourney(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="documind_test_")
        self.db_path = os.path.join(self.tmpdir, "test.db")
        self.storage_dir = os.path.join(self.tmpdir, "storage")
        self.app = create_app(db_path=self.db_path, storage_dir=self.storage_dir)
        self.client = self.app.test_client()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _auth_headers(self, token, ws_id=None):
        h = {"Authorization": f"Bearer {token}"}
        if ws_id:
            h["X-Workspace-Id"] = ws_id
        return h

    def test_end_to_end_saas_journey(self):
        # 1. Health & frontend root
        h = self.client.get("/api/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.get_json()["version"], "3.0.0")
        self.assertEqual(self.client.get("/").status_code, 200)

        # Unauthenticated protection
        self.assertEqual(self.client.get("/api/documents").status_code, 401)

        # 2. Register & login
        reg = self.client.post("/api/auth/register", json={
            "email": "alice@example.com",
            "name": "Alice",
            "password": "password123",
        })
        self.assertEqual(reg.status_code, 201)
        token = reg.get_json()["token"]

        login = self.client.post("/api/auth/login", json={
            "email": "alice@example.com",
            "password": "password123",
        })
        self.assertEqual(login.status_code, 200)

        # 3. Create workspace & collection
        ws_resp = self.client.post(
            "/api/workspaces",
            json={"name": "Legal Team"},
            headers=self._auth_headers(token),
        )
        self.assertEqual(ws_resp.status_code, 201)
        ws_id = ws_resp.get_json()["id"]
        headers = self._auth_headers(token, ws_id)

        col_resp = self.client.post("/api/collections", json={"name": "Contracts"}, headers=headers)
        self.assertEqual(col_resp.status_code, 201)
        col_id = col_resp.get_json()["id"]

        # 4. Upload TXT document
        up1 = self.client.post(
            "/api/upload",
            data={
                "files": (io.BytesIO(SAMPLE_CONTRACT_TEXT.encode("utf-8")), "sla_v1.txt"),
                "collection_id": col_id,
            },
            content_type="multipart/form-data",
            headers=headers,
        )
        self.assertEqual(up1.status_code, 201)
        doc1_id = up1.get_json()["uploaded"][0]["id"]

        # 5. Duplicate detection
        dup = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(SAMPLE_CONTRACT_TEXT.encode("utf-8")), "sla_v1_copy.txt")},
            content_type="multipart/form-data",
            headers=headers,
        )
        self.assertEqual(dup.status_code, 409)

        # 6. Upload second document (v2)
        up2 = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(SAMPLE_CONTRACT_V2.encode("utf-8")), "sla_v2.txt")},
            content_type="multipart/form-data",
            headers=headers,
        )
        self.assertEqual(up2.status_code, 201)
        doc2_id = up2.get_json()["uploaded"][0]["id"]

        # 7. Upload DOCX document if python-docx is installed
        try:
            import docx

            buf = io.BytesIO()
            d = docx.Document()
            d.add_paragraph("DOCX Policy: All backups are encrypted with AES-256 and retained for 90 days.")
            d.save(buf)
            buf.seek(0)
            up_docx = self.client.post(
                "/api/upload",
                data={"files": (buf, "backup_policy.docx")},
                content_type="multipart/form-data",
                headers=headers,
            )
            self.assertEqual(up_docx.status_code, 201)
        except ImportError:
            pass

        # 8. Preview & re-index
        prev = self.client.get(f"/api/documents/{doc1_id}/content", headers=headers)
        self.assertEqual(prev.status_code, 200)
        self.assertGreater(len(prev.get_json()["chunks"]), 0)

        reidx = self.client.post(
            f"/api/documents/{doc1_id}/reindex",
            json={"chunk_size": 120, "overlap": 20},
            headers=headers,
        )
        self.assertEqual(reidx.status_code, 200)

        # 9. QA query with citations + conversation persistence
        q1 = self.client.post(
            "/api/query",
            json={"question": "What service credits apply if uptime drops below 95%?"},
            headers=headers,
        )
        self.assertEqual(q1.status_code, 200)
        q1_data = q1.get_json()
        self.assertIn("50%", q1_data["answer"])
        self.assertGreater(len(q1_data["citations"]), 0)
        conv_id = q1_data["conversation_id"]

        # Multi-document comparison
        cmp_resp = self.client.post(
            "/api/query",
            json={
                "question": "Compare uptime guarantees and liability caps",
                "task_type": "compare",
                "doc_ids": [doc1_id, doc2_id],
                "conversation_id": conv_id,
            },
            headers=headers,
        )
        self.assertEqual(cmp_resp.status_code, 200)
        self.assertIn("sla_v1.txt", cmp_resp.get_json()["answer"])

        # Summarization & structured extraction
        summ = self.client.post(
            "/api/query",
            json={"question": "Summarize SLA", "task_type": "summarize", "doc_ids": [doc1_id]},
            headers=headers,
        )
        self.assertEqual(summ.status_code, 200)
        ext = self.client.post(
            "/api/query",
            json={"question": "Extract dates and percentages", "task_type": "extract", "doc_ids": [doc1_id]},
            headers=headers,
        )
        self.assertEqual(ext.status_code, 200)
        self.assertIn("99.95%", ext.get_json()["structured_data"]["percentages"])

        # Verify conversation persisted messages
        conv = self.client.get(f"/api/conversations/{conv_id}", headers=headers)
        self.assertEqual(conv.status_code, 200)
        self.assertEqual(len(conv.get_json()["messages"]), 4)

        # 10. Error handling: empty question & unsupported format
        self.assertEqual(self.client.post("/api/query", json={"question": "   "}, headers=headers).status_code, 400)
        bad_up = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(b"x"), "script.exe")},
            content_type="multipart/form-data",
            headers=headers,
        )
        self.assertEqual(bad_up.status_code, 400)

        # 11. RBAC: register viewer and confirm read-only enforcement
        vreg = self.client.post("/api/auth/register", json={
            "email": "viewer@example.com",
            "name": "Bob",
            "password": "password123",
        })
        vtoken = vreg.get_json()["token"]
        add_m = self.client.post(
            f"/api/workspaces/{ws_id}/members",
            json={"email": "viewer@example.com", "role": "viewer"},
            headers=headers,
        )
        self.assertEqual(add_m.status_code, 200)
        vheaders = self._auth_headers(vtoken, ws_id)
        self.assertEqual(self.client.get("/api/documents", headers=vheaders).status_code, 200)
        self.assertEqual(self.client.delete(f"/api/documents/{doc2_id}", headers=vheaders).status_code, 403)

        # 12. Delete document
        del_r = self.client.delete(f"/api/documents/{doc2_id}", headers=headers)
        self.assertEqual(del_r.status_code, 200)

        # 13. Analytics & Audit logs reflect actual DB state
        an = self.client.get("/api/analytics", headers=headers)
        self.assertEqual(an.status_code, 200)
        self.assertGreaterEqual(an.get_json()["ai_usage"]["total_queries"], 4)
        self.assertGreaterEqual(an.get_json()["documents"]["total"], 1)

        aud = self.client.get("/api/audit-logs", headers=headers)
        self.assertEqual(aud.status_code, 200)
        actions = [a["action"] for a in aud.get_json()]
        self.assertIn("document.upload", actions)
        self.assertIn("document.delete", actions)


class TestGeminiAdapterMocked(unittest.TestCase):
    """Verifies Gemini request format, header auth, grounding context, fallback, and refusal."""

    def test_gemini_success_header_auth_and_citation_preservation(self):
        import json
        from unittest.mock import patch, MagicMock

        engine = RAGEngine(chunk_size=100, overlap=20)
        engine.add_document(SAMPLE_CONTRACT_TEXT, source_name="sla_contract.pdf")
        captured = {}

        def fake_urlopen(req, timeout=20):
            captured["url"] = req.full_url
            captured["headers"] = dict(req.header_items())
            captured["body"] = json.loads(req.data.decode("utf-8"))
            resp = MagicMock()
            resp.__enter__.return_value = resp
            resp.read.return_value = json.dumps({
                "candidates": [{"content": {"parts": [{"text": "Under Section 2.2, outages below 95.0% receive a 50% credit [sla_contract.pdf, p.1]."}]}}]
            }).encode("utf-8")
            return resp

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-test-key", "GEMINI_MODEL": "gemini-2.5-flash"}, clear=False):
            with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                res = engine.query("What service credits apply if uptime drops below 95%?")

        self.assertEqual(res["telemetry"]["answer_source"], "gemini")
        self.assertEqual(res["telemetry"]["mode"], "gemini:gemini-2.5-flash")
        self.assertIsNone(res["telemetry"]["llm_fallback_reason"])
        self.assertNotIn("fake-test-key", captured["url"])
        self.assertEqual(captured["headers"].get("X-goog-api-key"), "fake-test-key")
        self.assertIn("50% service credit", captured["body"]["contents"][0]["parts"][0]["text"])
        self.assertGreater(len(res["citations"]), 0)
        self.assertEqual(res["citations"][0]["source"], "sla_contract.pdf")

    def test_gemini_rate_limit_falls_back_to_local_without_key_leak(self):
        import urllib.error
        from unittest.mock import patch

        engine = RAGEngine(chunk_size=100, overlap=20)
        engine.add_document(SAMPLE_CONTRACT_TEXT, source_name="sla_contract.pdf")

        def raise_429(req, timeout=20):
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, None)

        with patch.dict(os.environ, {"GEMINI_API_KEY": "secret-should-not-leak"}, clear=False):
            with patch("urllib.request.urlopen", side_effect=raise_429):
                res = engine.query("What service credits apply if uptime drops below 95%?")

        self.assertEqual(res["telemetry"]["answer_source"], "local_fallback")
        self.assertEqual(res["telemetry"]["llm_fallback_reason"], "gemini_rate_limited_429")
        self.assertIn("50%", res["answer"])
        self.assertNotIn("secret-should-not-leak", json.dumps(res)) if "json" in globals() else None
        self.assertNotIn("secret-should-not-leak", str(res))

    def test_gemini_skipped_on_insufficient_evidence_refusal(self):
        from unittest.mock import patch

        engine = RAGEngine(chunk_size=100, overlap=20, similarity_threshold=0.15)
        engine.add_document(SAMPLE_CONTRACT_TEXT, source_name="sla_contract.pdf")

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-test-key"}, clear=False):
            with patch("urllib.request.urlopen") as mock_open:
                res = engine.query("What is the recipe for chocolate chip cookies?")
                mock_open.assert_not_called()

        self.assertEqual(res["telemetry"]["mode"], "grounded_refusal")
        self.assertEqual(len(res["citations"]), 0)


if __name__ == "__main__":
    unittest.main()
