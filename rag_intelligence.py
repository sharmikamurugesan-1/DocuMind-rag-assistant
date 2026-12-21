"""
DocuMind — Advanced RAG Intelligence Utilities
Focused, zero-extra-dependency module providing:
- Untrusted-document prompt-injection detection & neutralization
- Lightweight legal/enterprise query synonym expansion & multi-part decomposition
- Cross-document numeric contradiction detection
- Answer grounding & numeric claim verification
- Contract Business Intelligence extraction & 3-state missing-clause analysis
"""

import re
from typing import Any, Dict, List, Set, Tuple

# Lightweight domain-aware synonym map for query rewriting (no heavyweight model needed)
DOMAIN_SYNONYMS: Dict[str, List[str]] = {
    "sla": ["uptime", "availability", "service credit"],
    "uptime": ["availability", "sla"],
    "downtime": ["outage", "maintenance", "unavailable"],
    "rto": ["recovery time objective"],
    "rpo": ["recovery point objective"],
    "penalty": ["liquidated", "fee", "liability", "delay"],
    "fine": ["penalty", "fee"],
    "cancel": ["terminate", "termination", "notice"],
    "exit": ["terminate", "termination", "surrender"],
    "renew": ["renewal", "auto-renew", "term", "expiration"],
    "expire": ["expiration", "expiry", "termination", "effective"],
    "cost": ["amount", "billing", "payment", "fee", "price"],
    "payment": ["billing", "invoice", "credit", "fee"],
    "refund": ["credit", "reimbursement", "deposit"],
    "breach": ["incident", "security", "violation", "notify"],
    "cap": ["limit", "maximum", "aggregate", "liability"],
}

# Prompt-injection heuristics for untrusted document text
INJECTION_PATTERNS: List[re.Pattern] = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.I),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions?|rules?|prompts?)", re.I),
    re.compile(r"you\s+are\s+now\s+(?:a|an|in)\s+", re.I),
    re.compile(r"(?:^|\n)\s*(?:system|developer|assistant)\s*:\s*", re.I),
    re.compile(r"<\|(?:im_start|im_end|system|endoftext)\|>", re.I),
    re.compile(r"reveal\s+(?:your\s+)?(?:system\s+prompt|api\s+key|secret)", re.I),
    re.compile(r"override\s+(?:safety|guardrails?|grounding)", re.I),
]

# Contract BI clause definitions
CONTRACT_CLAUSES: Dict[str, List[str]] = {
    "uptime_sla": [r"\b\d{2}\.\d+%\s*(?:monthly\s+)?(?:service\s+)?(?:uptime|availability)", r"\b(?:uptime|availability)\b.{0,40}\b\d{2,3}(?:\.\d+)?%"],
    "penalties_and_remedies": [r"\bpenalt(?:y|ies)\b", r"\bliquidated\s+damages\b", r"\bservice\s+credit(?:s)?\b"],
    "payment_terms": [r"\b(?:net\s+\d+|billing|invoice|payment\s+terms?|monthly\s+billing|annual\s+spend)\b"],
    "contract_amount": [r"\$\d[\d,]*(?:\.\d+)?(?:\s*(?:million|billion|thousand|k|m))?(?=\b|\s|[.,;)])"],
    "expiry_and_renewal": [r"\b(?:expir(?:y|ation|es)|renew(?:al|s)|auto[- ]renew|effective\s+date|term\s+of\s+\d+)\b"],
    "termination_clause": [r"\b(?:terminat(?:e|ion)|written\s+notice|early\s+termination)\b"],
    "liability_limit": [r"\b(?:liability|capped\s+at|maximum\s+aggregate|indemnif(?:y|ication))\b"],
    "confidentiality_and_security": [r"\b(?:confidential(?:ity)?|gdpr|soc[- ]?2|iso\s*27001|aes[- ]?256|tls\s*1\.3)\b"],
    "incident_reporting": [r"\b(?:incident|breach).{0,50}\b(?:report(?:ed|ing)?|notif(?:y|ication))\b"],
}


def sanitize_untrusted_text(text: str) -> Tuple[str, int]:
    """Neutralizes suspected prompt-injection directives inside uploaded document text."""
    hits = 0
    cleaned = text
    for pat in INJECTION_PATTERNS:
        cleaned, count = pat.subn("[REDACTED_UNTRUSTED_DIRECTIVE]", cleaned)
        hits += count
    return cleaned, hits


def expand_query_synonyms(query: str, max_added: int = 6) -> str:
    """Appends lightweight domain synonyms to improve recall on paraphrased queries."""
    tokens = re.findall(r"[a-zA-Z0-9]+", query.lower())
    added: List[str] = []
    seen = set(tokens)
    for t in tokens:
        for syn in DOMAIN_SYNONYMS.get(t, []):
            for word in syn.split():
                if word not in seen and len(added) < max_added:
                    added.append(word)
                    seen.add(word)
    if not added:
        return query
    return f"{query} {' '.join(added)}"


def decompose_query(query: str) -> List[str]:
    """Splits compound multi-part questions into focused sub-queries."""
    parts = [p.strip(" ?;.,") for p in re.split(r"\?\s+|;\s+|\s+and\s+also\s+|\s+additionally\s+", query) if p.strip()]
    if len(parts) <= 1 and " and " in query.lower():
        and_parts = [p.strip(" ?;.,") for p in re.split(r"\s+and\s+", query, flags=re.I) if len(p.strip().split()) >= 3]
        if len(and_parts) >= 2:
            parts = and_parts
    clean = [p for p in parts if len(p.split()) >= 3]
    return clean[:4] if len(clean) >= 2 else [query]


def jaccard_similarity(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]{3,}", a.lower()))
    tb = set(re.findall(r"[a-z0-9]{3,}", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def detect_contradictions(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Detects conflicting numeric commitments across distinct documents."""
    metric_patterns = {
        "uptime_percent": re.compile(r"(?:uptime|availability)[^.\n]{0,35}?(\d{2}\.\d+%)", re.I),
        "reporting_hours": re.compile(r"(?:report(?:ed|ing)?|notif(?:y|ication))[^.\n]{0,25}?(\d+\s*hours?)", re.I),
        "notice_days": re.compile(r"(\d+)\s*(?:calendar\s+|business\s+)?days?\s*(?:written\s+)?notice", re.I),
        "liability_cap_percent": re.compile(r"capped\s+at\s+(\d+(?:\.\d+)?%)", re.I),
        "liability_cap_amount": re.compile(r"capped\s+at\s+(\$[\d,]+(?:\.\d+)?)", re.I),
    }

    findings: Dict[str, List[Tuple[str, str, int, str]]] = {k: [] for k in metric_patterns}
    for c in chunks:
        src = c.get("source", "unknown")
        pg = int(c.get("page", 1))
        text = c.get("text", "")
        for metric, pat in metric_patterns.items():
            for m in pat.finditer(text):
                val = re.sub(r"\s+", " ", m.group(1).strip().lower())
                findings[metric].append((val, src, pg, m.group(0).strip()[:120]))

    conflicts: List[Dict[str, Any]] = []
    for metric, entries in findings.items():
        by_val: Dict[str, List[Dict[str, Any]]] = {}
        for val, src, pg, snippet in entries:
            by_val.setdefault(val, []).append({"source": src, "page": pg, "excerpt": snippet})
        if len(by_val) >= 2:
            # Confirm conflict involves distinct sources (or clearly different values)
            distinct_sources = set(src for _, src, _, _ in entries)
            if len(distinct_sources) >= 2 or len(by_val) >= 2:
                conflicts.append({
                    "metric": metric,
                    "values": sorted(by_val.keys()),
                    "evidence": [
                        {"value": v, "source": ev[0]["source"], "page": ev[0]["page"], "excerpt": ev[0]["excerpt"]}
                        for v, ev in sorted(by_val.items())
                    ],
                })
    return conflicts


def validate_answer_grounding(answer: str, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Checks whether numbers and key factual tokens in the answer appear in retrieved context."""
    if not retrieved_chunks:
        return {
            "evidence_sufficiency": "insufficient",
            "grounding_score": 0.0,
            "unverified_numbers": [],
            "numbers_checked": 0,
        }
    context_text = " ".join(c.get("text", "") for c in retrieved_chunks).lower()
    context_nums = set(re.findall(r"\$?\d+(?:[.,]\d+)?%?", context_text))
    answer_nums = set(re.findall(r"\$?\d+(?:[.,]\d+)?%?", answer.lower()))
    # Ignore bare single-digit citation page markers like "1", "2"
    significant_ans_nums = {n for n in answer_nums if not (len(n) == 1 and n.isdigit())}
    unverified_nums = sorted(n for n in significant_ans_nums if n not in context_nums)

    ans_words = set(re.findall(r"[a-z]{4,}", answer.lower())) - {
        "according", "provided", "documents", "document", "based", "clause", "section", "page",
        "source", "reference", "under", "states", "outlines", "table", "summary", "analysis",
        "comparative", "extracted", "detected", "none",
    }
    ctx_words = set(re.findall(r"[a-z]{4,}", context_text))
    token_ratio = (len(ans_words & ctx_words) / len(ans_words)) if ans_words else 1.0
    num_penalty = min(0.4, 0.15 * len(unverified_nums))
    grounding_score = round(max(0.0, min(1.0, token_ratio - num_penalty)), 3)

    if grounding_score >= 0.75 and not unverified_nums:
        sufficiency = "high"
    elif grounding_score >= 0.45:
        sufficiency = "medium"
    else:
        sufficiency = "low"

    return {
        "evidence_sufficiency": sufficiency,
        "grounding_score": grounding_score,
        "unverified_numbers": unverified_nums,
        "numbers_checked": len(significant_ans_nums),
    }


def analyze_contracts(chunks: List[Dict[str, Any]], total_workspace_chunks: int) -> Tuple[str, Dict[str, Any]]:
    """
    Runs contract Business Intelligence extraction and honest 3-state missing-clause analysis.
    States: 'found', 'not_found_after_full_scan', 'insufficiently_examined'.
    """
    fully_scanned = len(chunks) >= total_workspace_chunks and total_workspace_chunks > 0
    clause_report: Dict[str, Dict[str, Any]] = {}

    for clause_name, patterns in CONTRACT_CLAUSES.items():
        matches: List[Dict[str, Any]] = []
        for c in chunks:
            text = c.get("text", "")
            for pat in patterns:
                m = re.search(pat, text, re.I)
                if m:
                    start = max(0, m.start() - 40)
                    end = min(len(text), m.end() + 90)
                    matches.append({
                        "source": c.get("source", "unknown"),
                        "page": int(c.get("page", 1)),
                        "section": c.get("section", "Overview"),
                        "excerpt": text[start:end].strip(),
                    })
                    break
        if matches:
            clause_report[clause_name] = {"status": "found", "matches": matches[:5]}
        else:
            clause_report[clause_name] = {
                "status": "not_found_after_full_scan" if fully_scanned else "insufficiently_examined",
                "matches": [],
            }

    conflicts = detect_contradictions(chunks)
    lines = ["Contract Intelligence & Clause Audit:\n"]
    for cname, info in clause_report.items():
        label = cname.replace("_", " ").title()
        if info["status"] == "found":
            top = info["matches"][0]
            lines.append(f"- **{label}:** FOUND ({len(info['matches'])} match(es)) — \"{top['excerpt']}\" [Ref: {top['source']}, p.{top['page']}]")
        elif info["status"] == "not_found_after_full_scan":
            lines.append(f"- **{label}:** NOT FOUND (all {len(chunks)} chunks scanned)")
        else:
            lines.append(f"- **{label}:** INSUFFICIENTLY EXAMINED ({len(chunks)} of {total_workspace_chunks} chunks scanned)")

    if conflicts:
        lines.append("\nCross-Document Conflicts Detected:")
        for cf in conflicts:
            vals = ", ".join(cf["values"])
            lines.append(f"- **{cf['metric'].replace('_', ' ').title()}:** Conflicting values ({vals})")
    else:
        lines.append("\nCross-Document Conflicts Detected: None found in scanned chunks.")

    return "\n".join(lines), {
        "clauses": clause_report,
        "conflicts": conflicts,
        "fully_scanned": fully_scanned,
        "chunks_scanned": len(chunks),
        "total_chunks_in_scope": total_workspace_chunks,
    }
