r"""Upload validated NimbusDesk child vectors to the configured Pinecone index.

Run from the NimbusDesk_RAG project root in the same CMD window where
PINECONE_API_KEY is set:
    .venv\Scripts\python.exe upsert_embeddings.py

Uses only Python's standard library. It never prints or saves the API key,
does not create/change an index, and resumes safely after acknowledged batches.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

INDEX_NAME = "nimbusdesk-mini-project"
EXPECTED_DIMENSION = 384
API_VERSION = "2025-10"
INPUT_PATH = Path("outputs/processed/embeddings/child_embeddings.jsonl")
REPORT_PATH = Path("outputs/processed/embeddings/pinecone_upsert_report.json")
CHECKPOINT_PATH = Path("outputs/processed/embeddings/pinecone_upsert_checkpoint.json")
MAX_BATCH_BYTES = 1_500_000
MAX_RETRIES = 5
PINECONE_API = "https://api.pinecone.io"


class PineconeHTTPError(RuntimeError):
    def __init__(self, status: int, detail: str):
        self.status = status
        super().__init__(f"Pinecone returned HTTP {status}: {detail}")


def request_json(url: str, api_key: str, method: str = "GET", body: Any = None) -> dict[str, Any]:
    payload = None if body is None else json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    headers = {
        "Api-Key": api_key,
        "Accept": "application/json",
        "X-Pinecone-Api-Version": API_VERSION,
    }
    if payload is not None:
        headers["Content-Type"] = "application/json"
    req = Request(url, data=payload, headers=headers, method=method)
    for attempt in range(MAX_RETRIES + 1):
        try:
            with urlopen(req, timeout=90) as response:
                raw = response.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:2000]
            if exc.code == 429 or 500 <= exc.code < 600:
                if attempt < MAX_RETRIES:
                    time.sleep(min(2 ** attempt, 20))
                    continue
            # Do not include request headers or the key in errors.
            raise PineconeHTTPError(exc.code, detail) from None
        except URLError as exc:
            if attempt < MAX_RETRIES:
                time.sleep(min(2 ** attempt, 20))
                continue
            raise RuntimeError(
                f"Could not reach Pinecone host {urlsplit(url).hostname}: {exc.reason}"
            ) from None
    raise RuntimeError("Pinecone request failed after retries.")


def load_vectors(path: Path) -> tuple[list[dict[str, Any]], str]:
    if not path.is_file():
        raise FileNotFoundError(f"Embedding file not found: {path}")
    raw_bytes = path.read_bytes()
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(raw_bytes.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        vector_id = row.get("id")
        values = row.get("values")
        metadata = row.get("metadata")
        if not isinstance(vector_id, str) or not vector_id:
            raise ValueError(f"Invalid vector ID on line {line_number}.")
        if vector_id in seen:
            raise ValueError(f"Duplicate vector ID in local file: {vector_id}")
        if not isinstance(values, list) or len(values) != EXPECTED_DIMENSION:
            raise ValueError(f"Vector {vector_id} is not {EXPECTED_DIMENSION}-dimensional.")
        if not isinstance(metadata, dict):
            raise ValueError(f"Vector {vector_id} has no metadata object.")
        # Pinecone metadata does not support JSON nulls or nested objects. Omit
        # optional null-valued fields; reject unexpected types before transmission.
        clean_metadata = {key: value for key, value in metadata.items() if value is not None}
        for key, value in clean_metadata.items():
            valid_scalar = isinstance(value, (str, int, float, bool))
            valid_string_list = isinstance(value, list) and all(isinstance(item, str) for item in value)
            if not (valid_scalar or valid_string_list):
                raise ValueError(f"Unsupported metadata value for {vector_id}.{key}.")
            if isinstance(value, float) and not __import__("math").isfinite(value):
                raise ValueError(f"Non-finite metadata number for {vector_id}.{key}.")
        if row.get("model") != "sentence-transformers/paraphrase-MiniLM-L6-v2":
            raise ValueError(f"Unexpected embedding model for {vector_id}.")
        seen.add(vector_id)
        rows.append({"id": vector_id, "values": values, "metadata": clean_metadata})
    if len(rows) != 895:
        raise ValueError(f"Expected 895 vectors, found {len(rows)}.")
    return rows, hashlib.sha256(raw_bytes).hexdigest()


def make_batches(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    batch: list[dict[str, Any]] = []
    size = len('{"vectors":[]}')
    for row in rows:
        row_size = len(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) + 1
        if row_size > MAX_BATCH_BYTES:
            raise ValueError(f"One vector record exceeds the safe request size: {row['id']}")
        if batch and (size + row_size > MAX_BATCH_BYTES or len(batch) >= 1000):
            batches.append(batch)
            batch = []
            size = len('{"vectors":[]}')
        batch.append(row)
        size += row_size
    if batch:
        batches.append(batch)
    return batches


def atomic_write(path: Path, obj: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def get_or_create_index(api_key: str) -> dict[str, Any]:
    index_url = f"{PINECONE_API}/indexes/{quote(INDEX_NAME, safe='')}"
    try:
        index = request_json(index_url, api_key)
    except PineconeHTTPError as exc:
        if exc.status != 404:
            raise
        print(f"Index {INDEX_NAME} is missing; creating a 384-dimensional cosine index.")
        print("Using AWS us-east-1, matching the existing indexes in this Pinecone project.")
        index = request_json(
            f"{PINECONE_API}/indexes",
            api_key,
            method="POST",
            body={
                "name": INDEX_NAME,
                "vector_type": "dense",
                "dimension": EXPECTED_DIMENSION,
                "metric": "cosine",
                "spec": {"serverless": {"cloud": "aws", "region": "us-east-1"}},
            },
        )

    if index.get("name") != INDEX_NAME:
        raise RuntimeError(f"Pinecone did not return the expected index {INDEX_NAME!r}.")
    if index.get("dimension") != EXPECTED_DIMENSION:
        raise RuntimeError(
            f"Index dimension is {index.get('dimension')!r}; expected {EXPECTED_DIMENSION}. No vectors were uploaded."
        )
    if index.get("metric") not in (None, "cosine"):
        raise RuntimeError(f"Index metric is {index.get('metric')!r}; expected 'cosine'. No vectors were uploaded.")

    # New serverless indexes can take a short time to become ready.
    for attempt in range(60):
        if index.get("status", {}).get("ready") is True:
            return index
        if attempt == 0:
            print("Waiting for the index to become ready...")
        time.sleep(5)
        index = request_json(index_url, api_key)
    raise RuntimeError("The index was created but did not become ready within five minutes; rerun to resume.")


def main() -> int:
    api_key = os.environ.get("PINECONE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY is not set in this CMD window. Set it there and rerun.")

    rows, input_hash = load_vectors(INPUT_PATH)
    OUTPUT = INPUT_PATH.parent
    OUTPUT.mkdir(parents=True, exist_ok=True)

    index = get_or_create_index(api_key)
    host = index.get("host", "").strip().rstrip("/")
    if not host:
        raise RuntimeError("Pinecone index response did not include a host.")
    if not host.startswith("https://"):
        host = "https://" + host

    batches = make_batches(rows)
    progress = {"input_sha256": input_hash, "index": INDEX_NAME, "host": host, "completed_batches": 0}
    if CHECKPOINT_PATH.exists():
        previous = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        if any(previous.get(k) != progress[k] for k in ("input_sha256", "index", "host")):
            raise RuntimeError("Existing upload checkpoint belongs to different input/index; refusing resume.")
        progress["completed_batches"] = int(previous.get("completed_batches", 0))
    if not 0 <= progress["completed_batches"] <= len(batches):
        raise RuntimeError("Upload checkpoint has an invalid batch position.")

    print(f"Index: {INDEX_NAME}")
    print(f"Dimension: {EXPECTED_DIMENSION}")
    print(f"Vectors: {len(rows)} in {len(batches)} batches")
    print(f"Already acknowledged: {progress['completed_batches']} batches")
    acknowledged = 0
    for batch_index in range(progress["completed_batches"], len(batches)):
        result = request_json(
            f"{host}/vectors/upsert",
            api_key,
            method="POST",
            body={"vectors": batches[batch_index]},
        )
        expected_count = len(batches[batch_index])
        if result.get("upsertedCount") != expected_count:
            raise RuntimeError(
                f"Batch {batch_index + 1} acknowledgment mismatch: expected {expected_count}, "
                f"received {result.get('upsertedCount')!r}."
            )
        acknowledged += expected_count
        progress["completed_batches"] = batch_index + 1
        atomic_write(CHECKPOINT_PATH, progress)
        print(f"Pinecone acknowledged {acknowledged}/{len(rows)} vectors in this run.")

    report = {
        "status": "passed",
        "index": INDEX_NAME,
        "index_host": host,
        "dimension": EXPECTED_DIMENSION,
        "source_file": str(INPUT_PATH),
        "source_sha256": input_hash,
        "source_vectors": len(rows),
        "upserted_vectors": len(rows),
        "batches": len(batches),
        "metric": index.get("metric"),
        "namespace": "",
        "operation": "upsert (existing IDs are overwritten if already present)",
    }
    atomic_write(REPORT_PATH, report)
    print("\nPINECONE UPSERT COMPLETE")
    print(f"Acknowledged vectors: {len(rows)}")
    print(f"Report: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
