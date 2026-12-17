"""Generate and validate local MiniLM embeddings for enriched child chunks.

Run from the project root with:
    .venv\Scripts\python.exe generate_embeddings.py

The script never connects to Pinecone and never changes its input files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L6-v2"
EXPECTED_DIMENSION = 384
BATCH_SIZE = 32
INPUT_PATH = Path("outputs/processed/enrichment/children_with_enrichment_final.json")
VALIDATION_INPUT = Path("outputs/processed/enrichment/consolidation_validation.json")
OUTPUT_DIR = Path("outputs/processed/embeddings")
CHECKPOINT_PATH = OUTPUT_DIR / "embedding_checkpoint.jsonl"
OUTPUT_PATH = OUTPUT_DIR / "child_embeddings.jsonl"
REPORT_PATH = OUTPUT_DIR / "embedding_validation.json"


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp_path, path)


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required input is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_checkpoint(path: Path, text_hashes: dict[str, str]) -> dict[str, dict[str, Any]]:
    saved: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return saved
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Checkpoint JSON error on line {line_number}: {exc}") from exc
            chunk_id = row.get("chunk_id")
            if chunk_id not in text_hashes:
                raise ValueError(f"Checkpoint has unexpected chunk_id: {chunk_id!r}")
            if row.get("model") != MODEL_NAME:
                raise ValueError("Checkpoint model differs; move/delete it before changing models.")
            if row.get("input_sha256") != text_hashes[chunk_id]:
                raise ValueError(f"Input text changed for checkpoint chunk {chunk_id}; refusing stale resume.")
            vector = row.get("values")
            if not isinstance(vector, list) or len(vector) != EXPECTED_DIMENSION:
                raise ValueError(f"Checkpoint vector for {chunk_id} is not {EXPECTED_DIMENSION}-dimensional.")
            if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in vector):
                raise ValueError(f"Checkpoint vector for {chunk_id} contains invalid values.")
            if chunk_id in saved:
                raise ValueError(f"Duplicate checkpoint chunk_id: {chunk_id}")
            saved[chunk_id] = row
    return saved


def _inline_label(text: str, label: str) -> str | None:
    match = re.search(rf"(?:^|\|\s*){re.escape(label)}\s*:\s*([^|\r\n]+)", text, flags=re.IGNORECASE | re.MULTILINE)
    return match.group(1).strip() if match and match.group(1).strip() else None


def add_document_metadata(children: list[dict[str, Any]]) -> None:
    """Carry explicit document-level labels to each child without changing its text or ID."""
    by_source: dict[str, dict[str, Any]] = {}
    for child in children:
        source = child.get("source_file") or (child.get("metadata") or {}).get("source_file")
        if not isinstance(source, str) or not source:
            continue
        metadata = child.get("metadata") or {}
        facts = by_source.setdefault(source, {})
        if metadata.get("version") is not None:
            facts.setdefault("document_version", str(metadata["version"]))
        if metadata.get("document_type") == "support_guide":
            text = "\n".join((str(child.get("original_text") or ""), str(child.get("search_text") or "")))
            product = _inline_label(text, "Product")
            product_version = _inline_label(text, "Product version")
            title = str(metadata.get("document_title") or "")
            if not product:
                product_match = re.search(r"\b(SyncBridge|SecureLogin|AuditExport)\b", title, flags=re.IGNORECASE)
                product = product_match.group(1) if product_match else None
            if product:
                facts.setdefault("product", product)
            if product_version:
                facts.setdefault("product_version", product_version)
    for child in children:
        source = child.get("source_file") or (child.get("metadata") or {}).get("source_file")
        if source in by_source:
            metadata = dict(child.get("metadata") or {})
            for key, value in by_source[source].items():
                metadata.setdefault(key, value)
            child["metadata"] = metadata


def make_row(child: dict[str, Any], vector: list[float], input_hash: str) -> dict[str, Any]:
    metadata = child.get("metadata") or {}
    enrichment = child.get("enrichment") or {}
    source_path = child.get("source_file") or metadata.get("source_file", "")
    evidence_text = "\n".join((str(child.get("original_text") or ""), str(child.get("search_text") or "")))
    error_codes = sorted({code.upper() for code in re.findall(
        r"\b(?:E\d{2}|EX-\d{3}|SAML-\d{3})\b", evidence_text, flags=re.IGNORECASE
    )})
    region = metadata.get("region")
    if isinstance(region, str) and region:
        region = region.strip().upper()
    pinecone_metadata: dict[str, Any] = {
        "chunk_id": child["chunk_id"],
        "parent_id": child["parent_id"],
        "source_path": source_path,
        "search_text": child["search_text"],
        "original_text": child.get("original_text", ""),
        "page": child.get("page_start"),
        "page_end": child.get("page_end", child.get("page_start")),
        "source_file": Path(source_path).name if source_path else "",
        "group_id": child.get("group_id") or metadata.get("group_id", ""),
        "document_type": metadata.get("document_type", ""),
        "document_title": metadata.get("document_title", ""),
        "document_version": metadata.get("document_version") or metadata.get("version") or "not specified",
        "effective_year": metadata.get("effective_year"),
        "region": region,
        "plan": metadata.get("plan"),
        "product": metadata.get("product"),
        "product_version": metadata.get("product_version"),
        "error_code": error_codes[0] if len(error_codes) == 1 else None,
        "error_codes": error_codes or None,
        "section": child.get("section") or child.get("section_title"),
        "status": metadata.get("status", ""),
        "approval_status": metadata.get("status"),
        "title": enrichment.get("title", ""),
        "summary": enrichment.get("summary", ""),
        "keywords": enrichment.get("keywords", []),
        "questions": enrichment.get("questions", []),
    }
    # Pinecone metadata is flat; omit missing values instead of sending nulls.
    pinecone_metadata = {key: value for key, value in pinecone_metadata.items() if value is not None}
    return {
        "id": child["chunk_id"],
        "chunk_id": child["chunk_id"],
        "parent_id": child["parent_id"],
        "model": MODEL_NAME,
        "dimension": EXPECTED_DIMENSION,
        "input_sha256": input_hash,
        "values": vector,
        "metadata": pinecone_metadata,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    validation = load_json(VALIDATION_INPUT)
    if validation.get("all_children_enriched") is not True:
        raise ValueError(f"Consolidation validation did not pass: {VALIDATION_INPUT}")

    children = load_json(INPUT_PATH)
    if not isinstance(children, list) or not children:
        raise ValueError("Enriched children input must be a non-empty JSON list.")
    add_document_metadata(children)
    by_id: dict[str, dict[str, Any]] = {}
    for index, child in enumerate(children):
        if not isinstance(child, dict):
            raise ValueError(f"Child at position {index} is not an object.")
        chunk_id = child.get("chunk_id")
        parent_id = child.get("parent_id")
        search_text = child.get("search_text")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(f"Child at position {index} has no valid chunk_id.")
        if not isinstance(parent_id, str) or not parent_id.strip():
            raise ValueError(f"Child {chunk_id} has no valid parent_id.")
        if not isinstance(search_text, str) or not search_text.strip():
            raise ValueError(f"Child {chunk_id} has empty search_text.")
        if not isinstance(child.get("enrichment"), dict):
            raise ValueError(f"Child {chunk_id} is missing enrichment data.")
        if chunk_id in by_id:
            raise ValueError(f"Duplicate child chunk_id: {chunk_id}")
        by_id[chunk_id] = child

    source_ids = set(by_id)
    if len(children) != validation.get("source_child_count"):
        raise ValueError("Input child count differs from the passed consolidation report.")
    text_hashes = {cid: sha256_text(child["search_text"]) for cid, child in by_id.items()}

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    completed = load_checkpoint(CHECKPOINT_PATH, text_hashes)
    if completed:
        print(f"Resuming: {len(completed)} of {len(children)} vectors already checkpointed.")

    pending_ids = [cid for cid in by_id if cid not in completed]
    if pending_ids:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("sentence-transformers is not installed in this Python environment.") from exc

        print(f"Loading {MODEL_NAME} locally (first run may download model files).")
        model = SentenceTransformer(MODEL_NAME, device="cpu")
        with CHECKPOINT_PATH.open("a", encoding="utf-8", newline="\n") as stream:
            for start in range(0, len(pending_ids), args.batch_size):
                batch_ids = pending_ids[start:start + args.batch_size]
                texts = [by_id[cid]["search_text"] for cid in batch_ids]
                vectors = model.encode(
                    texts,
                    batch_size=args.batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                if vectors.shape != (len(batch_ids), EXPECTED_DIMENSION):
                    raise ValueError(f"Model returned unexpected vector shape: {vectors.shape}")
                for cid, vector in zip(batch_ids, vectors):
                    row = make_row(by_id[cid], vector.astype(float).tolist(), text_hashes[cid])
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    stream.flush()
                    completed[cid] = row
                print(f"Embedded {len(completed)}/{len(children)}")

    missing = sorted(source_ids - set(completed))
    unexpected = sorted(set(completed) - source_ids)
    duplicates = len(completed) != len(children)  # duplicates are rejected while loading
    invalid_vectors = []
    norms = []
    for cid, row in completed.items():
        values = row["values"]
        norm = math.sqrt(sum(float(v) ** 2 for v in values))
        norms.append(norm)
        if len(values) != EXPECTED_DIMENSION or not all(math.isfinite(float(v)) for v in values):
            invalid_vectors.append(cid)
        elif not 0.999 <= norm <= 1.001:
            invalid_vectors.append(cid)

    passed = not missing and not unexpected and not duplicates and not invalid_vectors
    if passed:
        # Rewrite final file from verified checkpoint in source order. The checkpoint remains
        # available for safe resume if a later stage is interrupted.
        temp_path = OUTPUT_PATH.with_suffix(OUTPUT_PATH.suffix + ".tmp")
        with temp_path.open("w", encoding="utf-8", newline="\n") as stream:
            for cid in by_id:
                stream.write(json.dumps(completed[cid], ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(temp_path, OUTPUT_PATH)

    report = {
        "status": "passed" if passed else "failed",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(INPUT_PATH),
        "output_file": str(OUTPUT_PATH) if passed else None,
        "checkpoint_file": str(CHECKPOINT_PATH),
        "model": MODEL_NAME,
        "expected_dimension": EXPECTED_DIMENSION,
        "normalized_embeddings": True,
        "source_children": len(children),
        "vectors_written": len(completed),
        "missing_chunk_ids": missing,
        "unexpected_chunk_ids": unexpected,
        "duplicate_vector_ids": [],
        "invalid_vector_ids": invalid_vectors,
        "norm_range": [min(norms), max(norms)] if norms else None,
        "pinecone_contacted": False,
        "original_input_modified": False,
    }
    atomic_json(REPORT_PATH, report)

    print("\nEMBEDDING VALIDATION")
    print("--------------------")
    print(f"Source children:       {len(children)}")
    print(f"Vectors generated:     {len(completed)}")
    print(f"Dimensions per vector: {EXPECTED_DIMENSION}")
    print(f"Missing vectors:       {len(missing)}")
    print(f"Unexpected vectors:    {len(unexpected)}")
    print(f"Invalid vectors:       {len(invalid_vectors)}")
    print(f"Pinecone contacted:    False")
    print(f"Validation status:     {'PASSED' if passed else 'FAILED'}")
    print(f"Output: {OUTPUT_PATH if passed else 'not written'}")
    print(f"Report: {REPORT_PATH}")
    return 0 if passed else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
