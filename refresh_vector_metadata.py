"""Prepare Pinecone metadata updates while reusing the saved 384-D vectors.

Run from the NimbusDesk_RAG project root:
    .venv\Scripts\python.exe refresh_vector_metadata.py

This writes a separate JSONL payload and validation report. It makes no network
request and never changes the original embeddings or source JSON files.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from generate_embeddings import (
    EXPECTED_DIMENSION,
    MODEL_NAME,
    add_document_metadata,
    make_row,
)

EMBEDDING_INPUT = Path("outputs/processed/embeddings/child_embeddings.jsonl")
CHILDREN_INPUT = Path("outputs/processed/enrichment/children_with_enrichment_final.json")
OUTPUT = Path("outputs/processed/embeddings/child_embeddings_metadata_refresh.jsonl")
REPORT = Path("outputs/processed/embeddings/metadata_refresh_validation.json")
EXPECTED_VECTORS = 895


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def load_jsonl(path: Path) -> tuple[list[dict[str, Any]], str]:
    raw = path.read_bytes()
    rows = []
    seen = set()
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        vector_id = row.get("id")
        if not isinstance(vector_id, str) or not vector_id.strip():
            raise ValueError(f"Invalid vector ID on line {line_number}.")
        if vector_id in seen:
            raise ValueError(f"Duplicate vector ID: {vector_id}")
        if row.get("model") != MODEL_NAME or row.get("dimension") != EXPECTED_DIMENSION:
            raise ValueError(f"Unexpected model or dimension for {vector_id}.")
        values = row.get("values")
        if not isinstance(values, list) or len(values) != EXPECTED_DIMENSION:
            raise ValueError(f"Vector {vector_id} is not {EXPECTED_DIMENSION}-dimensional.")
        seen.add(vector_id)
        rows.append(row)
    return rows, hashlib.sha256(raw).hexdigest()


def main() -> int:
    if not EMBEDDING_INPUT.is_file() or not CHILDREN_INPUT.is_file():
        raise FileNotFoundError("Required local child embeddings or enriched children file is missing.")
    old_rows, original_hash = load_jsonl(EMBEDDING_INPUT)
    children = json.loads(CHILDREN_INPUT.read_text(encoding="utf-8"))
    if not isinstance(children, list) or len(old_rows) != EXPECTED_VECTORS or len(children) != EXPECTED_VECTORS:
        raise ValueError(f"Expected exactly {EXPECTED_VECTORS} old vectors and children.")
    add_document_metadata(children)
    child_by_id = {child.get("chunk_id"): child for child in children}
    if len(child_by_id) != len(children) or not all(isinstance(key, str) and key for key in child_by_id):
        raise ValueError("Enriched children contain missing or duplicate chunk IDs.")
    old_by_id = {row["id"]: row for row in old_rows}
    if set(old_by_id) != set(child_by_id):
        raise ValueError("Embedding IDs and enriched child IDs do not match; refusing to prepare a partial refresh.")

    output_rows = []
    metadata_key_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    guides_missing_product = []
    guide_codes_by_source: dict[str, set[str]] = {}
    max_metadata_bytes = 0
    for vector_id, old in old_by_id.items():
        child = child_by_id[vector_id]
        values = old["values"]
        updated = make_row(child, values, old.get("input_sha256", ""))
        if updated["id"] != vector_id or updated["values"] != values:
            raise ValueError(f"ID or vector values changed for {vector_id}; this must be a metadata-only update.")
        metadata = updated["metadata"]
        if not metadata.get("original_text") or not metadata.get("search_text"):
            raise ValueError(f"Evidence text is missing for {vector_id}.")
        if not isinstance(metadata.get("page"), int) or not isinstance(metadata.get("page_end"), int):
            raise ValueError(f"Page addresses are missing for {vector_id}.")
        if metadata.get("document_type") == "support_guide":
            if not metadata.get("product") or not metadata.get("product_version"):
                guides_missing_product.append(vector_id)
            codes = metadata.get("error_codes") or ([metadata["error_code"]] if metadata.get("error_code") else [])
            guide_codes_by_source.setdefault(metadata["source_path"], set()).update(codes)
        source_counts[metadata["source_path"]] += 1
        metadata_key_counts.update(metadata.keys())
        max_metadata_bytes = max(
            max_metadata_bytes,
            len(json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")),
        )
        output_rows.append(updated)
    if guides_missing_product:
        raise ValueError(f"Support guide product/version metadata is missing for {len(guides_missing_product)} vector(s).")
    guides_without_codes = [source for source, codes in guide_codes_by_source.items() if not codes]
    if guides_without_codes:
        raise ValueError(f"No error-code mentions were extracted from support guide(s): {guides_without_codes}")

    lines = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in output_rows)
    atomic_text(OUTPUT, lines)
    report = {
        "status": "passed",
        "index": "nimbusdesk-mini-project",
        "namespace": "",
        "model": MODEL_NAME,
        "dimension": EXPECTED_DIMENSION,
        "vectors": len(output_rows),
        "source_embeddings_sha256": original_hash,
        "vector_values_reused": True,
        "ids_unchanged": True,
        "source_documents": len(source_counts),
        "metadata_fields": sorted(metadata_key_counts),
        "support_guide_product_version_validated": True,
        "support_guide_error_codes_extracted_at_chunk_level": True,
        "maximum_metadata_record_bytes": max_metadata_bytes,
        "source_vector_counts": dict(sorted(source_counts.items())),
        "prepared_file": str(OUTPUT),
        "pinecone_changed": False,
    }
    atomic_text(REPORT, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"Prepared metadata for {len(output_rows)} existing vectors across {len(source_counts)} documents.")
    print("The 384-D vector values and all IDs are unchanged; no embeddings were regenerated.")
    print(f"Payload: {OUTPUT}")
    print(f"Validation: {REPORT}")
    print("Pinecone was not contacted or changed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
