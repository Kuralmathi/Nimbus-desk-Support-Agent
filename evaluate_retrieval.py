r"""Evaluate NimbusDesk Pinecone retrieval against the 50-question answer key.

Run from the NimbusDesk_RAG project root in Windows CMD:
    .venv\Scripts\python.exe evaluate_retrieval.py

The question vectors are created locally. The API key is read from the current
CMD environment and is never printed or saved. This evaluates retrieval only;
it does not generate answers or change Pinecone data.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L6-v2"
INDEX_NAME = "nimbusdesk-mini-project"
EXPECTED_DIMENSION = 384
API_VERSION = "2025-10"
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT.parent / "nimbusdesk_data"
QUESTIONS_PATH = DATA_DIR / "sample_questions.json"
ANSWER_KEY_PATH = DATA_DIR / "instructor_answer_key.json"
CHILD_PATH = PROJECT_ROOT / "outputs" / "processed" / "enrichment" / "children_with_enrichment_final.json"
REPORT_PATH = PROJECT_ROOT / "outputs" / "processed" / "embeddings" / "retrieval_evaluation.json"
PINECONE_API = "https://api.pinecone.io"
TOP_K = 50


def request_json(url: str, api_key: str, body: dict | None = None) -> dict:
    payload = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {
        "Api-Key": api_key,
        "Accept": "application/json",
        "X-Pinecone-Api-Version": API_VERSION,
    }
    if payload is not None:
        headers["Content-Type"] = "application/json"
    req = Request(url, data=payload, headers=headers, method="GET" if body is None else "POST")
    for attempt in range(5):
        try:
            with urlopen(req, timeout=90) as response:
                raw = response.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1500]
            if (exc.code == 429 or 500 <= exc.code < 600) and attempt < 4:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"Pinecone returned HTTP {exc.code}: {detail}") from None
        except URLError as exc:
            if attempt < 4:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(
                f"Could not reach Pinecone host {urlsplit(url).hostname}: {exc.reason}"
            ) from None
    raise RuntimeError("Pinecone request failed after retries.")


def load_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def get_index_host(api_key: str) -> str:
    index = request_json(f"{PINECONE_API}/indexes/{quote(INDEX_NAME, safe='')}", api_key)
    if index.get("name") != INDEX_NAME:
        raise RuntimeError(f"Pinecone did not return the expected index {INDEX_NAME!r}.")
    if index.get("status", {}).get("ready") is not True:
        raise RuntimeError(f"Pinecone index {INDEX_NAME!r} is not ready.")
    if index.get("dimension") != EXPECTED_DIMENSION:
        raise RuntimeError(
            f"Index has {index.get('dimension')!r} dimensions; expected {EXPECTED_DIMENSION}."
        )
    host = index.get("host", "").strip().rstrip("/")
    if not host:
        raise RuntimeError("Pinecone index response did not include a host.")
    return host if host.startswith("https://") else "https://" + host


def make_filter(context: dict, include_year: bool = True) -> dict | None:
    clauses = []
    for key in (("effective_year", "document_type") if include_year else ("document_type",)):
        value = context.get(key)
        if value is not None:
            clauses.append({key: {"$eq": value}})
    region = context.get("region")
    if isinstance(region, str) and region:
        region = region.upper()
        # Universal records should remain eligible alongside the requested region.
        clauses.append({"$or": [{"region": {"$eq": region}}, {"region": {"$eq": "GLOBAL"}}]})
    plan = context.get("plan")
    if isinstance(plan, str) and plan:
        # Some cross-domain support guides do not have a plan-specific metadata value.
        clauses.append({"$or": [
            {"plan": {"$eq": plan}},
            {"plan": {"$eq": "All plans"}},
            {"plan": {"$exists": False}},
        ]})
    product = context.get("product")
    if isinstance(product, str) and product:
        clauses.append({"product": {"$eq": product}})
    error_code = context.get("error_code")
    if isinstance(error_code, str) and error_code:
        code = error_code.upper()
        clauses.append({"$or": [
            {"error_code": {"$eq": code}},
            {"error_codes": {"$in": [code]}},
        ]})
    product_version = context.get("product_version")
    compare_product_versions = context.get("compare_product_versions")
    if isinstance(compare_product_versions, list) and compare_product_versions:
        clauses.append({"product_version": {"$in": compare_product_versions}})
    elif isinstance(product_version, str) and product_version:
        clauses.append({"product_version": {"$eq": product_version}})
    compare_years = context.get("compare_years")
    if include_year and "effective_year" not in context and isinstance(compare_years, list) and compare_years:
        clauses.append({"effective_year": {"$in": compare_years}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def page_overlap(child: dict, evidence: dict) -> bool:
    pages = evidence.get("pages") or []
    if not pages:
        return True
    start = child.get("page_start")
    end = child.get("page_end", start)
    return isinstance(start, int) and isinstance(end, int) and any(start <= p <= end for p in pages)


def missing_scope_fields(context: dict, matches: list[dict], child_by_id: dict) -> list[str]:
    regions, plans = set(), set()
    for match in matches:
        child = child_by_id.get(match.get("id"))
        metadata = (child or {}).get("metadata") or {}
        region = metadata.get("region")
        plan = metadata.get("plan")
        if region and region != "GLOBAL":
            regions.add(str(region))
        if plan:
            plans.add(str(plan))
    missing = []
    if not context.get("region") and len(regions) > 1:
        missing.append("region")
    if not context.get("plan") and len(plans) > 1:
        missing.append("plan")
    return missing


def evaluate_question(question: dict, key: dict, child_by_id: dict, host: str,
                      api_key: str, vector: list[float]) -> dict:
    context = question.get("context") or {}
    metadata_filter = make_filter(context)
    body = {
        "vector": vector,
        "topK": TOP_K,
        "includeMetadata": True,
        "includeValues": False,
    }
    if metadata_filter:
        body["filter"] = metadata_filter
    result = request_json(f"{host}/query", api_key, body)
    matches = result.get("matches", [])
    strict_match_count = len(matches)
    fallback_used = False
    fallback_filter = None
    fallback_match_count = 0
    if not matches and ("effective_year" in context or "compare_years" in context):
        # If the requested edition has no indexed matches, search global and
        # plan-neutral scope guidance across years. Results stay labeled as fallback.
        fallback_context = {key: context[key] for key in ("region", "plan") if key in context}
        fallback_filter = make_filter(fallback_context, include_year=False)
        fallback_body = dict(body)
        if fallback_filter:
            fallback_body["filter"] = fallback_filter
        else:
            fallback_body.pop("filter", None)
        fallback_result = request_json(f"{host}/query", api_key, fallback_body)
        matches = fallback_result.get("matches", [])
        fallback_match_count = len(matches)
        fallback_used = bool(matches)
    evidence = key.get("evidence") or []
    found_evidence = []
    summarized_matches = []
    for match in matches:
        child = child_by_id.get(match.get("id"))
        if child is None:
            continue
        source_file = child.get("source_file") or (child.get("metadata") or {}).get("source_file")
        candidate = {
            "id": match.get("id"),
            "score": match.get("score"),
            "source_file": source_file,
            "page_start": child.get("page_start"),
            "page_end": child.get("page_end"),
            "parent_id": child.get("parent_id"),
        }
        summarized_matches.append(candidate)
        for evidence_item in evidence:
            if source_file == evidence_item.get("source_file") and page_overlap(child, evidence_item):
                ref = {"source_file": evidence_item.get("source_file"), "pages": evidence_item.get("pages") or []}
                if ref not in found_evidence:
                    found_evidence.append(ref)

    expected_refs = []
    for item in evidence:
        ref = {"source_file": item.get("source_file"), "pages": item.get("pages") or []}
        if ref not in expected_refs:
            expected_refs.append(ref)
    expected_behavior = key.get("expected_behavior", "unknown")
    # Score source-page retrieval whenever the answer key provides evidence,
    # including evidence used to support an abstention or clarification.
    can_score = bool(expected_refs)
    hit_count = len(found_evidence)
    missing_scope = missing_scope_fields(context, matches, child_by_id)
    clarification_triggered = expected_behavior == "clarify" and bool(missing_scope)
    return {
        "id": question.get("id"),
        "question": question.get("question"),
        "context": context,
        "query_filter": metadata_filter or {},
        "expected_behavior": expected_behavior,
        "clarification_triggered": clarification_triggered,
        "missing_scope_fields": missing_scope,
        "expected_evidence": expected_refs,
        "cross_year_fallback_used": fallback_used,
        "fallback_filter": fallback_filter or {},
        "strict_match_count": strict_match_count,
        "fallback_match_count": fallback_match_count,
        "found_evidence": found_evidence,
        "evidence_hit_count": hit_count,
        "evidence_total": len(expected_refs),
        "evidence_coverage": (hit_count / len(expected_refs)) if expected_refs else None,
        "evidence_hit_at_k": (hit_count > 0) if can_score else None,
        "scored": can_score,
        "match_count": len(matches),
        "top_matches": summarized_matches[:TOP_K],
    }


def main() -> int:
    api_key = os.environ.get("PINECONE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY is not set in this CMD window. Set it there and rerun.")
    questions_data = load_json(QUESTIONS_PATH)
    answer_data = load_json(ANSWER_KEY_PATH)
    questions = questions_data.get("questions")
    answers = answer_data.get("answers")
    if not isinstance(questions, list) or len(questions) != 50:
        raise ValueError("Expected exactly 50 questions in sample_questions.json.")
    if not isinstance(answers, list) or len(answers) != 50:
        raise ValueError("Expected exactly 50 answer entries in instructor_answer_key.json.")
    answer_by_id = {item.get("id"): item for item in answers}
    question_ids = {item.get("id") for item in questions}
    if question_ids != set(answer_by_id) or len(answer_by_id) != 50:
        raise ValueError("Question IDs and answer-key IDs do not match exactly.")

    children = load_json(CHILD_PATH)
    child_by_id = {item.get("chunk_id"): item for item in children if isinstance(item.get("chunk_id"), str)}
    if len(child_by_id) != len(children):
        raise ValueError("The enriched-children file contains missing or duplicate chunk IDs.")

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("sentence-transformers is not installed in this Python environment.") from exc

    host = get_index_host(api_key)
    print(f"Loading {MODEL_NAME} and embedding {len(questions)} questions locally...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    texts = [item["question"] for item in questions]
    vectors = model.encode(
        texts, batch_size=16, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=True,
    )
    if tuple(vectors.shape) != (50, EXPECTED_DIMENSION):
        raise ValueError(f"Unexpected question-vector shape: {vectors.shape}")

    details = []
    for index, question in enumerate(questions, 1):
        detail = evaluate_question(
            question, answer_by_id[question["id"]], child_by_id,
            host, api_key, vectors[index - 1].astype(float).tolist(),
        )
        details.append(detail)
        status = "hit" if detail["evidence_hit_at_k"] is True else (
            "clarify" if detail["clarification_triggered"] else (
                "miss" if detail["evidence_hit_at_k"] is False else "not-scored"
            )
        )
        print(f"{index:02d}/50 {detail['id']} {status} | evidence {detail['evidence_hit_count']}/{detail['evidence_total']} | matches {detail['match_count']}")

    scored = [item for item in details if item["scored"]]
    hit_count = sum(item["evidence_hit_at_k"] is True for item in scored)
    average_coverage = (
        sum(item["evidence_coverage"] or 0 for item in scored) / len(scored)
        if scored else 0.0
    )
    clarification_cases = [item for item in details if item["expected_behavior"] == "clarify"]
    clarification_successes = sum(item["clarification_triggered"] for item in clarification_cases)
    cross_year_fallbacks = sum(item["cross_year_fallback_used"] for item in details)
    by_behavior = {}
    for behavior in sorted({item["expected_behavior"] for item in details}):
        group = [item for item in details if item["expected_behavior"] == behavior]
        group_scored = [item for item in group if item["scored"]]
        by_behavior[behavior] = {
            "questions": len(group),
            "scored": len(group_scored),
            "evidence_hit_at_k": sum(item["evidence_hit_at_k"] is True for item in group_scored),
        }

    report = {
        "status": "completed",
        "index": INDEX_NAME,
        "model": MODEL_NAME,
        "top_k": TOP_K,
        "retrieval_method": "scoped top-K; when empty, cross-year search retains region/plan scope and GLOBAL/plan-neutral records",
        "question_count": len(questions),
        "scored_question_count": len(scored),
        "evidence_hit_questions": hit_count,
        "evidence_hit_rate_at_k": hit_count / len(scored) if scored else None,
        "average_expected_evidence_coverage": average_coverage,
        "clarification_cases": len(clarification_cases),
        "clarification_successes": clarification_successes,
        "cross_year_fallbacks": cross_year_fallbacks,
        "behavior_summary": by_behavior,
        "details": details,
        "answer_generation_evaluated": False,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nRETRIEVAL EVALUATION SUMMARY")
    print("----------------------------")
    print(f"Questions:                 {len(questions)}")
    print(f"Evidence-scored questions: {len(scored)}")
    print(f"Evidence hit@{TOP_K}:             {hit_count}/{len(scored)}")
    print(f"Average evidence coverage: {average_coverage:.1%}")
    print(f"Clarification behavior:    {clarification_successes}/{len(clarification_cases)}")
    print(f"Cross-year fallbacks used: {cross_year_fallbacks}")
    print(f"Detailed report: {REPORT_PATH}")
    print("Answer generation evaluated: False")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
