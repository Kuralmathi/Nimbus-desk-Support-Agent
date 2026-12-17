"""Upsert the staged metadata-only payload to the existing NimbusDesk index.

Safe default is a local dry run. Add --apply to update the existing Pinecone
IDs. This never creates an index and never deletes vectors.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import quote
from typing import Any

import upsert_embeddings as upload

INDEX_NAME = "nimbusdesk-mini-project"
INPUT_PATH = Path("outputs/processed/embeddings/child_embeddings_metadata_refresh.jsonl")
CHECKPOINT_PATH = Path("outputs/processed/embeddings/pinecone_metadata_refresh_checkpoint.json")
REPORT_PATH = Path("outputs/processed/embeddings/pinecone_metadata_refresh_report.json")
EXPECTED_DIMENSION = 384


def index_info(api_key: str) -> dict[str, Any]:
    url = f"{upload.PINECONE_API}/indexes/{quote(INDEX_NAME, safe='')}"
    index = upload.request_json(url, api_key)
    if index.get("name") != INDEX_NAME:
        raise RuntimeError(f"Pinecone did not return the expected index {INDEX_NAME!r}.")
    if index.get("dimension") != EXPECTED_DIMENSION:
        raise RuntimeError("Index dimension differs from 384; no vectors were changed.")
    if index.get("metric") not in (None, "cosine"):
        raise RuntimeError("Index metric differs from cosine; no vectors were changed.")
    if index.get("status", {}).get("ready") is not True:
        raise RuntimeError("The existing Pinecone index is not ready.")
    host = str(index.get("host", "")).strip().rstrip("/")
    if not host:
        raise RuntimeError("Pinecone index response did not include a host.")
    if not host.startswith("https://"):
        host = "https://" + host
    return {"host": host, "index": index}


def validate_scoped_metadata(rows: list[dict[str, Any]]) -> None:
    required = {"source_path", "source_file", "document_version", "page", "page_end", "original_text"}
    for row in rows:
        metadata = row.get("metadata") or {}
        missing = required - set(metadata)
        if missing:
            raise ValueError(f"Vector {row['id']} is missing required audit metadata: {sorted(missing)}")
        if metadata.get("document_type") == "support_guide":
            guide_required = {"product", "product_version"}
            guide_missing = guide_required - set(metadata)
            if guide_missing:
                raise ValueError(f"Support guide vector {row['id']} is missing filter fields: {sorted(guide_missing)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Upsert the validated payload into the existing Pinecone index.")
    args = parser.parse_args()

    rows, payload_hash = upload.load_vectors(INPUT_PATH)
    if len(rows) != 895:
        raise ValueError(f"Expected 895 vectors; found {len(rows)}.")
    validate_scoped_metadata(rows)
    batches = upload.make_batches(rows)
    print(f"Index: {INDEX_NAME} (existing index only)")
    print(f"Metadata updates: {len(rows)} existing IDs in {len(batches)} batches")
    print("Vector values and IDs are unchanged; no embedding generation or deletion is planned.")
    if not args.apply:
        print("DRY RUN: nothing was sent to Pinecone. Add --apply to perform the metadata upsert.")
        return 0

    api_key = os.environ.get("PINECONE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY is not set in this CMD window.")
    info = index_info(api_key)
    host = info["host"]
    progress: dict[str, Any] = {
        "input_sha256": payload_hash,
        "index": INDEX_NAME,
        "host": host,
        "completed_batches": 0,
    }
    if CHECKPOINT_PATH.exists():
        previous = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        if any(previous.get(key) != progress[key] for key in ("input_sha256", "index", "host")):
            raise RuntimeError("Existing metadata-refresh checkpoint belongs to different input/index; refusing resume.")
        progress["completed_batches"] = int(previous.get("completed_batches", 0))
    if not 0 <= progress["completed_batches"] <= len(batches):
        raise RuntimeError("Metadata-refresh checkpoint has an invalid batch position.")

    for batch_index in range(progress["completed_batches"], len(batches)):
        batch = batches[batch_index]
        result = upload.request_json(
            f"{host}/vectors/upsert",
            api_key,
            method="POST",
            body={"vectors": batch, "namespace": ""},
        )
        if result.get("upsertedCount") != len(batch):
            raise RuntimeError(
                f"Batch {batch_index + 1} acknowledgment mismatch: expected {len(batch)}, "
                f"received {result.get('upsertedCount')!r}."
            )
        progress["completed_batches"] = batch_index + 1
        upload.atomic_write(CHECKPOINT_PATH, progress)
        print(f"Pinecone acknowledged metadata update {progress['completed_batches']}/{len(batches)} batches.")

    report = {
        "status": "passed",
        "index": INDEX_NAME,
        "index_host": host,
        "namespace": "",
        "dimension": EXPECTED_DIMENSION,
        "vectors_updated": len(rows),
        "batches": len(batches),
        "input_sha256": payload_hash,
        "operation": "upsert existing IDs with unchanged vector values and expanded metadata",
        "vectors_deleted": 0,
    }
    upload.atomic_write(REPORT_PATH, report)
    print(f"METADATA UPDATE COMPLETE: {len(rows)} existing vectors acknowledged.")
    print(f"Report: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
