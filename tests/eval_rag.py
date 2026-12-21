"""
Reproducible RAG Retrieval Evaluation Benchmark for DocuMind.
Corpus: 8 realistic enterprise documents, 16 page-level chunks, 18 labeled queries
(exact keyword, paraphrased/semantic, multi-doc, conflict, distractor, refusal).
Compares:
  1. Baseline BM25-only
  2. TF-IDF cosine-only
  3. Upgraded Hybrid (BM25 + TF-IDF + LSA/SVD RRF + Reranking + Dedup + Synonym Expansion)
Reports Hit@3, MRR, Recall@3, Precision@3, NDCG@3, Refusal Accuracy, and Avg Latency (ms).
Run: python tests/eval_rag.py
"""

import os
import sys
import time
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag_engine import RAGEngine

EVAL_CORPUS = [
    (
        "cloud_sla_v1.pdf",
        """--- PAGE 1 ---
SECTION 1: AVAILABILITY & MAINTENANCE
Provider commits to 99.90% monthly uptime for core cloud hosting. Planned maintenance runs Sundays 02:00 UTC to 04:00 UTC with 72 hours advance notice.
--- PAGE 2 ---
SECTION 2: PENALTIES & LIABILITY
Late delivery beyond 14 business days incurs a 1.5% weekly penalty fee, capped at 15% aggregate liability. Either party may terminate with 30 days written notice.""",
    ),
    (
        "cloud_sla_v2.pdf",
        """--- PAGE 1 ---
SECTION 1: UPGRADED AVAILABILITY
Provider commits to 99.95% monthly uptime. Critical outages below 95.0% receive a 50% billing credit.
--- PAGE 2 ---
SECTION 2: INCIDENT REPORTING & CAPS
Security incidents must be reported within 12 hours. Aggregate delay liability is capped at $500,000. Effective Date: July 1, 2026.""",
    ),
    (
        "security_policy.pdf",
        """--- PAGE 1 ---
SECTION 1: ENCRYPTION STANDARDS
All stored customer records must use AES-256-GCM encryption. Data in transit requires TLS 1.3 minimum.
--- PAGE 2 ---
SECTION 2: DISASTER RECOVERY
Maximum recovery time objective (RTO) is 4 hours and recovery point objective (RPO) is 15 minutes. Security breaches must be reported within 24 hours. Annual audit budget is $120,000.""",
    ),
    (
        "commercial_lease.pdf",
        """--- PAGE 1 ---
SECTION 4: EARLY TERMINATION
Tenant may exit early by providing 90 calendar days written notice and paying three months base rent.
--- PAGE 2 ---
SECTION 7: SECURITY DEPOSIT
The $25,000 security deposit is refunded within 30 days of premises surrender, minus wear and tear inspection deductions.""",
    ),
    (
        "employment_agreement.pdf",
        """--- PAGE 1 ---
SECTION 9: RESTRICTIVE COVENANTS
Executive agrees to a 12-month non-compete restriction across North America and the European Union after separation.
--- PAGE 2 ---
SECTION 14: SEVERANCE & IP
Termination without cause provides 12 months base salary severance. All inventions created during work hours belong exclusively to the Company.""",
    ),
    (
        "architecture_spec.pdf",
        """--- PAGE 1 ---
SPEC 2.1: LATENCY SLOS
Checkout authorization API must maintain P95 latency under 120ms and P99 latency under 350ms at 25,000 transactions per second.
--- PAGE 2 ---
SPEC 6.2: RATE LIMITING
Client API keys are limited to 500 requests per minute. Excess traffic triggers HTTP 429 with Retry-After headers.""",
    ),
    (
        "vendor_invoice_terms.txt",
        """--- PAGE 1 ---
PAYMENT TERMS
Standard invoices are payable Net 45 days from invoice receipt via ACH wire transfer.
--- PAGE 2 ---
LATE FEES
Overdue balances accrue 1.0% monthly interest after a 10-day grace period.""",
    ),
    (
        "hr_travel_policy.txt",
        """--- PAGE 1 ---
DOMESTIC TRAVEL
Economy class airfare is reimbursed up to $650 round-trip with itemized receipts submitted within 14 days.
--- PAGE 2 ---
MEAL PER DIEM
Daily meal allowance is capped at $75 per day excluding alcohol.""",
    ),
]

EVAL_QUERIES = [
    ("What is the RTO and RPO target?", {"security_policy.pdf"}, False),
    ("What encryption standard is required for stored data?", {"security_policy.pdf"}, False),
    ("How long to refund the security deposit?", {"commercial_lease.pdf"}, False),
    ("What notice is needed to cancel the commercial lease early?", {"commercial_lease.pdf"}, False),
    ("What service credit applies if uptime falls below 95%?", {"cloud_sla_v2.pdf"}, False),
    ("When is scheduled maintenance downtime allowed?", {"cloud_sla_v1.pdf"}, False),
    ("What is the penalty fee for late delivery?", {"cloud_sla_v1.pdf"}, False),
    ("What is the incident breach reporting timeline?", {"cloud_sla_v2.pdf", "security_policy.pdf"}, False),
    ("Compare uptime SLA commitments across versions", {"cloud_sla_v1.pdf", "cloud_sla_v2.pdf"}, False),
    ("What is the liability cap amount?", {"cloud_sla_v2.pdf"}, False),
    ("How long is the executive non-compete period?", {"employment_agreement.pdf"}, False),
    ("What triggers HTTP 429 throttling?", {"architecture_spec.pdf"}, False),
    ("What is the P99 latency target for checkout?", {"architecture_spec.pdf"}, False),
    ("What are the Net invoice payment days?", {"vendor_invoice_terms.txt"}, False),
    ("What is the daily meal allowance per diem?", {"hr_travel_policy.txt"}, False),
    ("What is the recipe for chocolate chip cookies?", set(), True),
    ("Who won the 2022 FIFA World Cup final?", set(), True),
    ("What is the current share price of Nvidia?", set(), True),
]


def evaluate_mode(engine: RAGEngine, name: str, mode: str):
    k = 3
    hits = 0
    mrr_sum = 0.0
    recall_sum = 0.0
    precision_sum = 0.0
    ndcg_sum = 0.0
    in_domain = 0
    refusal_ok = 0
    refusal_total = 0
    latencies = []

    for q, expected, expect_refusal in EVAL_QUERIES:
        t0 = time.perf_counter()
        if mode == "bm25":
            scores = engine._bm25_scores(q, engine.chunks)
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
            res_chunks = [engine.chunks[i] for i, _ in ranked]
        elif mode == "tfidf":
            scores = engine._vector_scores(q, engine.chunks)
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
            res_chunks = [engine.chunks[i] for i, _ in ranked]
        else:
            res = engine.query(q, top_k=k, provider="local")
            res_chunks = res["citations"]
        latencies.append((time.perf_counter() - t0) * 1000.0)

        got_sources = [c["source"] for c in res_chunks]
        if expect_refusal:
            refusal_total += 1
            if not got_sources:
                refusal_ok += 1
            continue

        in_domain += 1
        found = [i + 1 for i, s in enumerate(got_sources) if s in expected]
        if found:
            hits += 1
            mrr_sum += 1.0 / found[0]
        seen_rel = set()
        dcg = 0.0
        for rank_idx, s in enumerate(got_sources, start=1):
            if s in expected and s not in seen_rel:
                seen_rel.add(s)
                dcg += 1.0 / math.log2(rank_idx + 1)
        ideal_rel = min(k, len(expected))
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_rel + 1)) or 1.0
        ndcg_sum += dcg / idcg
        recall_sum += len(seen_rel) / len(expected)
        precision_sum += len(seen_rel) / max(1, len(got_sources))

    print(
        f"{name:<28} | Hit@{k}: {hits}/{in_domain} | MRR: {mrr_sum/in_domain:.3f} "
        f"| R@{k}: {recall_sum/in_domain:.3f} | P@{k}: {precision_sum/in_domain:.3f} "
        f"| NDCG@{k}: {ndcg_sum/in_domain:.3f} | Ref: {refusal_ok}/{refusal_total} "
        f"| {sum(latencies)/len(latencies):.2f} ms"
    )


def main():
    engine = RAGEngine(chunk_size=180, overlap=25, similarity_threshold=0.12)
    for fname, text in EVAL_CORPUS:
        engine.add_document(text, source_name=fname)
    print(f"Corpus: {len(EVAL_CORPUS)} docs, {len(engine.chunks)} chunks, {len(EVAL_QUERIES)} eval queries\n")
    evaluate_mode(engine, "Baseline BM25-only", "bm25")
    evaluate_mode(engine, "TF-IDF Cosine-only", "tfidf")
    evaluate_mode(engine, "Hybrid BM25+TF-IDF+LSA RRF", "hybrid")


if __name__ == "__main__":
    main()
