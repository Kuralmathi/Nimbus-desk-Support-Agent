"""Generate draft answers for the 50-question NimbusDesk benchmark.

Answers are generated from Pinecone results with a local Ollama model. The
instructor answer key is added to the report only after generation; it is never
sent to the answer model. This script performs read-only Pinecone searches and
does not modify the index.

Run from the NimbusDesk_RAG project root in Windows CMD:
    .venv\\Scripts\\python.exe evaluate_answers.py --top-k 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import answer
import retrieve

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT.parent / "nimbusdesk_data"
QUESTIONS_PATH = DATA_DIR / "sample_questions.json"
ANSWER_KEY_PATH = DATA_DIR / "instructor_answer_key.json"
REPORT_PATH = PROJECT_ROOT / "outputs" / "processed" / "answers" / "answer_evaluation_scopefixed_v4.json"
DEFAULT_MODEL = answer.DEFAULT_MODEL


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp_path, path)


def expected_evidence(answer_key: dict) -> list[dict]:
    result = []
    for item in answer_key.get("evidence") or []:
        ref = {"source_file": item.get("source_file"), "pages": item.get("pages") or [], "quote": item.get("quote", "")}
        if ref not in result:
            result.append(ref)
    return result


def source_summary(passages: list[dict]) -> list[dict]:
    return [
        {
            "ref": item.get("ref"),
            "source_file": item.get("source"),
            "pages": item.get("pages"),
            "child_id": item.get("child_id"),
            "evidence_text": item.get("child_text", ""),
            "parent_context": item.get("parent_text", ""),
        }
        for item in passages
    ]


def load_checkpoint(path: Path, metadata: dict) -> dict:
    if not path.is_file():
        return {"metadata": metadata, "completed": {}}
    saved = load_json(path)
    if saved.get("metadata") != metadata:
        raise RuntimeError(
            f"An existing evaluation report was created with different inputs or settings: {path}\n"
            "Rename that report if you want to start a fresh evaluation."
        )
    if not isinstance(saved.get("completed"), dict):
        raise ValueError("Existing evaluation report has an invalid checkpoint section.")
    return saved


def scope_for(question: dict) -> dict:
    context = dict(question.get("context") or {})
    # The answer runner uses only these known Pinecone metadata filters.
    return {key: context[key] for key in (
        "region", "plan", "effective_year", "document_type", "compare_years",
        "policy_topic", "product", "product_version", "compare_product_versions", "error_code",
    ) if key in context}


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and save local answers for the 50-question benchmark.")
    parser.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL))
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", answer.DEFAULT_OLLAMA_URL))
    parser.add_argument("--top-k", type=int, default=20, help="Retrieved child passages per question (1-20).")
    parser.add_argument("--limit", type=int, default=0, help="Process at most this many new questions; 0 processes all remaining questions.")
    parser.add_argument("--ids", default="", help="Comma-separated question IDs to run first, e.g. Q09,Q10,Q11.")
    args = parser.parse_args()
    if not 1 <= args.top_k <= 20:
        raise ValueError("--top-k must be between 1 and 20.")
    if args.limit < 0:
        raise ValueError("--limit cannot be negative.")

    api_key = os.environ.get("PINECONE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY is not set in this CMD window. Set it there and rerun.")
    questions_data = load_json(QUESTIONS_PATH)
    key_data = load_json(ANSWER_KEY_PATH)
    questions = questions_data.get("questions")
    keys = key_data.get("answers")
    if not isinstance(questions, list) or len(questions) != 50:
        raise ValueError("Expected exactly 50 questions in sample_questions.json.")
    if not isinstance(keys, list) or len(keys) != 50:
        raise ValueError("Expected exactly 50 references in instructor_answer_key.json.")
    key_by_id = {row.get("id"): row for row in keys}
    if len(key_by_id) != 50 or {q.get("id") for q in questions} != set(key_by_id):
        raise ValueError("Question IDs and reference-answer IDs do not match exactly.")

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("sentence-transformers is not installed in this Python environment.") from exc

    metadata = {
        "question_file_sha256": sha256_file(QUESTIONS_PATH),
        "answer_key_sha256": sha256_file(ANSWER_KEY_PATH),
        "retrieval_model": retrieve.MODEL_NAME,
        "answer_model": args.model,
        "top_k": args.top_k,
        "answer_script_sha256": sha256_file(Path(answer.__file__).resolve()),
    }
    checkpoint = load_checkpoint(REPORT_PATH, metadata)
    completed = checkpoint["completed"]
    requested_ids = {item.strip().upper() for item in args.ids.split(",") if item.strip()}
    known_ids = {q["id"] for q in questions}
    if requested_ids - known_ids:
        raise ValueError("Unknown question IDs: " + ", ".join(sorted(requested_ids - known_ids)))
    pending = [q for q in questions if q["id"] not in completed and (not requested_ids or q["id"] in requested_ids)]
    if args.limit:
        pending = pending[:args.limit]
    if not pending:
        print(f"All {len(questions)} questions are already in the report: {REPORT_PATH}")
        return 0

    print(f"Loading retrieval model {retrieve.MODEL_NAME} once for this run...")
    retrieval_model = SentenceTransformer(retrieve.MODEL_NAME, device="cpu")
    index_host = retrieve.get_index_host(api_key)
    print(f"Generating answers for {len(pending)} question(s) with local Ollama model {args.model}.")
    print("This uses read-only Pinecone searches. The reference answers are not given to the generator.")

    for question in pending:
        qid = question["id"]
        key = key_by_id[qid]
        passages, cross_year, state = answer.retrieve_context(
            question["question"], api_key, args.top_k,
            scope=scope_for(question), retrieval_model=retrieval_model, index_host=index_host,
        )
        if state == "clarification":
            generated = "The matching documents differ by a missing scope. Please specify the requested region or plan."
            actual_behavior = "clarify"
        elif not passages:
            generated = "I could not find enough matching document evidence to answer confidently."
            actual_behavior = "insufficient_evidence"
        else:
            evidence, cited_passages = answer.format_evidence(passages)
            generated = answer.generate_answer(
                question["question"], evidence, args.model, args.ollama_url, cross_year,
            )
            generated = answer.add_exact_source_commands(question["question"], generated, cited_passages)
            passages = cited_passages
            actual_behavior = "answer"

        # The reference answer is attached only after answer generation is done.
        completed[qid] = {
            "id": qid,
            "question": question["question"],
            "scope": scope_for(question),
            "expected_behavior": key.get("expected_behavior", "unknown"),
            "actual_behavior": actual_behavior,
            "generated_answer": generated,
            "reference_answer": key.get("answer", ""),
            "expected_evidence": expected_evidence(key),
            "retrieved_sources": source_summary(passages),
            "cross_year_fallback_used": cross_year,
            "manual_review": "pending",
        }
        checkpoint.update({
            "status": "in_progress",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "completed": completed,
        })
        atomic_json(REPORT_PATH, checkpoint)
        print(f"Saved {qid}: expected={key.get('expected_behavior', 'unknown')}, generated={actual_behavior}")

    checkpoint.update({
        "status": "completed" if len(completed) == len(questions) else "in_progress",
        "question_count": len(questions),
        "completed_count": len(completed),
        "answer_quality_score": None,
        "manual_review_required": True,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "completed": completed,
    })
    atomic_json(REPORT_PATH, checkpoint)
    print("\nANSWER GENERATION BENCHMARK")
    print("---------------------------")
    print(f"Reference questions: {len(questions)}")
    print(f"Answers saved:       {len(completed)}/{len(questions)}")
    print("Quality scores:      Not assigned; review generated answers against reference answers.")
    print(f"Report: {REPORT_PATH}")
    print("Rerunning resumes completed questions; the Pinecone index is not modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
