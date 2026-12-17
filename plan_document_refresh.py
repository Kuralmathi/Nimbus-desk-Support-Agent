r"""Create a local, reviewable plan for refreshing one document in Pinecone.

This tool has no Pinecone/network code. It snapshots the locally acknowledged
895-vector upload, then compares a regenerated child_embeddings.jsonl file
against that snapshot. It writes proposed upserts and stale IDs for review.

Run from the NimbusDesk_RAG project root:
    .venv\Scripts\python.exe plan_document_refresh.py --snapshot
    .venv\Scripts\python.exe plan_document_refresh.py --plan --source access_policies\access-policy-2026.pdf
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

INDEX_NAME = "nimbusdesk-mini-project"
MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L6-v2"
DIMENSION = 384
EMBEDDINGS = Path("outputs/processed/embeddings/child_embeddings.jsonl")
UPSERT_REPORT = Path("outputs/processed/embeddings/pinecone_upsert_report.json")
MANIFEST = Path("outputs/processed/embeddings/indexed_vectors_manifest.json")
PLAN = Path("outputs/processed/embeddings/document_refresh_plan.json")
UPSERT_ROWS = Path("outputs/processed/embeddings/document_refresh_upsert.jsonl")


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    os.replace(temp, path)


def canonical_hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_rows(path: Path) -> tuple[dict[str, dict[str, Any]], str]:
    if not path.is_file():
        raise FileNotFoundError(f"Embedding file not found: {path}")
    raw = path.read_bytes()
    rows: dict[str, dict[str, Any]] = {}
    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on embedding line {line_no}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Embedding line {line_no} is not an object.")
        vector_id, values, metadata = row.get("id"), row.get("values"), row.get("metadata")
        if not isinstance(vector_id, str) or not vector_id.strip():
            raise ValueError(f"Embedding line {line_no} has no valid vector ID.")
        if vector_id in rows:
            raise ValueError(f"Duplicate vector ID: {vector_id}")
        if row.get("model") != MODEL_NAME or row.get("dimension") != DIMENSION:
            raise ValueError(f"Vector {vector_id} uses an unexpected model or dimension.")
        if not isinstance(values, list) or len(values) != DIMENSION:
            raise ValueError(f"Vector {vector_id} must contain {DIMENSION} values.")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            raise ValueError(f"Vector {vector_id} contains a non-finite or invalid number.")
        if not isinstance(metadata, dict) or not isinstance(metadata.get("source_file"), str) or not metadata["source_file"]:
            raise ValueError(f"Vector {vector_id} has no source_file metadata.")
        if row.get("input_sha256") and not isinstance(row["input_sha256"], str):
            raise ValueError(f"Vector {vector_id} has an invalid input hash.")
        rows[vector_id] = row
    if not rows:
        raise ValueError("Embedding input contains no vectors.")
    return rows, hashlib.sha256(raw).hexdigest()


def vector_signature(row: dict[str, Any]) -> str:
    return canonical_hash({
        "model": row.get("model"),
        "dimension": row.get("dimension"),
        "input_sha256": row.get("input_sha256"),
        "values": row["values"],
        "metadata": row["metadata"],
    })


def source_counts(rows: dict[str, dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(row["metadata"]["source_file"] for row in rows.values()).items()))


def snapshot() -> None:
    if MANIFEST.exists():
        raise FileExistsError(f"Snapshot already exists: {MANIFEST}. Refusing to overwrite the baseline.")
    rows, input_hash = load_rows(EMBEDDINGS)
    if not UPSERT_REPORT.is_file():
        raise FileNotFoundError(f"Successful upload report not found: {UPSERT_REPORT}")
    report = json.loads(UPSERT_REPORT.read_text(encoding="utf-8"))
    if report.get("status") != "passed" or report.get("index") != INDEX_NAME:
        raise ValueError("Upload report does not confirm a passed upload to the expected index.")
    if report.get("dimension") != DIMENSION or report.get("namespace", "") != "":
        raise ValueError("Upload report dimension or namespace differs from this project's index.")
    if report.get("source_sha256") != input_hash:
        raise ValueError("Current embeddings do not match the file hash in the successful upload report.")
    if report.get("source_vectors") != len(rows) or report.get("upserted_vectors") != len(rows):
        raise ValueError("Upload report vector counts do not match the local embeddings.")
    manifest = {
        "format_version": 1,
        "basis": "local successful upsert report; Pinecone was not queried",
        "index": INDEX_NAME,
        "namespace": "",
        "dimension": DIMENSION,
        "model": MODEL_NAME,
        "embedding_file_sha256": input_hash,
        "vector_count": len(rows),
        "source_counts": source_counts(rows),
        "vectors": {
            vector_id: {
                "signature": vector_signature(row),
                "source_file": row["metadata"]["source_file"],
            }
            for vector_id, row in sorted(rows.items())
        },
    }
    atomic_write(MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved local baseline for {len(rows)} acknowledged vectors: {MANIFEST}")
    print("No Pinecone request was made; the baseline is based on the successful local upload report.")


def make_plan(source: str) -> None:
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Create the baseline first with --snapshot: {MANIFEST}")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("index") != INDEX_NAME or manifest.get("dimension") != DIMENSION:
        raise ValueError("Snapshot is for a different index or vector dimension.")
    old = manifest.get("vectors")
    if not isinstance(old, dict) or not old:
        raise ValueError("Snapshot has no valid vector inventory.")
    current, current_hash = load_rows(EMBEDDINGS)
    old_ids, new_ids = set(old), set(current)
    added = new_ids - old_ids
    removed = old_ids - new_ids
    common_changed = {
        vector_id for vector_id in old_ids & new_ids
        if old[vector_id].get("signature") != vector_signature(current[vector_id])
    }
    upsert_ids = added | common_changed
    changed_ids = upsert_ids | removed
    wrong_scope = []
    for vector_id in sorted(changed_ids):
        previous_source = old.get(vector_id, {}).get("source_file")
        new_source = current.get(vector_id, {}).get("metadata", {}).get("source_file")
        if previous_source != source and new_source != source:
            wrong_scope.append(vector_id)
    if wrong_scope:
        sample = ", ".join(wrong_scope[:5])
        raise ValueError(
            f"Changes include {len(wrong_scope)} vector(s) outside --source {source!r} (for example {sample}). "
            "No plan was written. Check that the source path is correct and unrelated inputs were not changed."
        )
    if not changed_ids:
        raise ValueError(f"No vector changes found for source {source!r}; no plan was written.")

    upsert_records = [current[vector_id] for vector_id in sorted(upsert_ids)]
    atomic_write(UPSERT_ROWS, "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in upsert_records))
    plan = {
        "status": "review_required",
        "index": INDEX_NAME,
        "namespace": "",
        "dimension": DIMENSION,
        "source_file": source,
        "baseline_vector_count": len(old),
        "current_vector_count": len(current),
        "current_embeddings_sha256": current_hash,
        "upsert_count": len(upsert_ids),
        "upsert_ids": sorted(upsert_ids),
        "delete_count": len(removed),
        "delete_ids": sorted(removed),
        "upsert_payload_file": str(UPSERT_ROWS),
        "order": "review plan; upsert and verify replacements/additions; only then consider deleting listed stale IDs",
        "pinecone_changed": False,
    }
    atomic_write(PLAN, json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    print(f"Refresh plan created for: {source}")
    print(f"Vectors to upsert (new or changed): {len(upsert_ids)}")
    print(f"Old IDs that would become stale: {len(removed)}")
    print(f"Review plan: {PLAN}")
    print(f"Upsert payload: {UPSERT_ROWS}")
    print("Pinecone was not contacted or changed. Stale IDs are only proposed for later review.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--snapshot", action="store_true", help="Save the local baseline from the acknowledged upload report.")
    mode.add_argument("--plan", action="store_true", help="Compare regenerated embeddings for one source document.")
    parser.add_argument("--source", help="Exact source_file value for --plan, as shown in embedding metadata.")
    args = parser.parse_args()
    if args.plan and not args.source:
        parser.error("--plan requires --source with the exact source_file value.")
    if args.snapshot and args.source:
        parser.error("--source is only used with --plan.")
    if args.snapshot:
        snapshot()
    else:
        make_plan(args.source.replace("\\", "/"))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
