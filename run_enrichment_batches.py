"""
NimbusDesk RAG - resumable LlamaCloud enrichment batch runner.

Run from the NimbusDesk_RAG project root:
  .venv\Scripts\python.exe run_enrichment_batches.py --limit 3

After checking LlamaCloud credit usage:
  .venv\Scripts\python.exe run_enrichment_batches.py --all

The runner:
- Never submits batch_001 (already completed).
- Processes batches sequentially.
- Saves each completed result before moving to the next batch.
- Skips completed batch result files when restarted.
- Stores submitted job IDs so an interrupted run can resume by polling
  the existing job rather than uploading/submitting it again.
- Validates that each input chunk_id appears exactly once in the result.
- Does not overwrite children.json; it writes a separate enrichment file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from llama_cloud import LlamaCloud
from pydantic import BaseModel, Field


ROOT = Path.cwd()
BATCH_DIR = ROOT / "outputs" / "processed" / "enrichment_batches"
MANIFEST_PATH = BATCH_DIR / "enrichment_batch_manifest.json"
OUTPUT_DIR = ROOT / "outputs" / "processed" / "enrichment"
RESULT_DIR = OUTPUT_DIR / "batch_results"
JOBS_PATH = OUTPUT_DIR / "submitted_jobs.json"
COMBINED_PATH = OUTPUT_DIR / "all_enrichments.json"
CHILDREN_PATH = ROOT / "outputs" / "processed" / "children.json"

TIER = "cost_effective"
POLL_SECONDS = 5
MAX_WAIT_SECONDS = 60 * 60


class ChildEnrichment(BaseModel):
    chunk_id: str = Field(description="Exact input chunk_id; do not modify.")
    title: str
    summary: str
    keywords: list[str]
    questions: list[str]


class BatchEnrichment(BaseModel):
    batch_id: str
    results: list[ChildEnrichment]


SYSTEM_PROMPT = (
    "For every child record, produce a concise title, faithful summary, keywords, "
    "and useful questions. Preserve negations, eligibility conditions, exceptions, "
    "dates, thresholds, and source meaning. Do not infer facts that are not present. "
    "Return exactly one result for each chunk_id. Copy chunk_id exactly. "
    "Use only the supplied child records as evidence."
)


def dump_model(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "dict"):
        return value.dict()
    return value


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def read_jobs() -> dict[str, Any]:
    if JOBS_PATH.exists():
        return load_json(JOBS_PATH)
    return {}


def get_job_id(job_record: Any) -> str | None:
    job_record = dump_model(job_record)
    if isinstance(job_record, dict):
        return job_record.get("id") or job_record.get("job_id")
    return None


def get_status(job: Any) -> str:
    data = dump_model(job)
    if isinstance(data, dict):
        status = data.get("status", "")
    else:
        status = getattr(job, "status", "")
    return str(status).upper().split(".")[-1]


def extract_result(job: Any) -> dict[str, Any]:
    data = dump_model(job)
    if not isinstance(data, dict):
        raise RuntimeError("Unexpected job response: cannot read job fields.")
    result = data.get("extract_result")
    if result is None:
        raise RuntimeError(
            "Job completed but extract_result is empty. "
            "The job response has been retained for investigation."
        )
    result = dump_model(result)
    if not isinstance(result, dict):
        raise RuntimeError("Unexpected extract_result format.")
    return result


def validate_result(batch: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    expected = [str(x["chunk_id"]) for x in batch["children"]]
    rows = result.get("results")

    if not isinstance(rows, list):
        raise ValueError("Extraction result does not contain a results list.")

    actual = []
    for row in rows:
        row = dump_model(row)
        if not isinstance(row, dict):
            raise ValueError("A result row is not a JSON object.")
        actual.append(str(row.get("chunk_id", "")))

    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    duplicates = sorted({x for x in actual if actual.count(x) > 1})

    if missing or unexpected or duplicates or len(actual) != len(expected):
        raise ValueError(
            "Chunk ID validation failed. "
            f"Missing={missing[:5]}, unexpected={unexpected[:5]}, "
            f"duplicates={duplicates[:5]}, expected={len(expected)}, got={len(actual)}"
        )

    # Validate every enrichment record against the required output fields.
    validated_rows = []
    for row in rows:
        validated_rows.append(ChildEnrichment.model_validate(dump_model(row)).model_dump())

    return {
        "batch_id": batch["batch_id"],
        "results": validated_rows,
    }


def poll_existing_job(client: LlamaCloud, job_id: str) -> Any:
    started = time.monotonic()
    while True:
        job = client.extract.get(job_id)
        status = get_status(job)
        print(f"    Job {job_id}: {status}", flush=True)

        if status in {"COMPLETED", "SUCCESS", "SUCCEEDED"}:
            return job
        if status in {"FAILED", "ERROR", "CANCELLED", "CANCELED"}:
            save_json(OUTPUT_DIR / f"{job_id}_failed_job.json", dump_model(job))
            raise RuntimeError(
                f"Extraction job {job_id} ended with status {status}. "
                "Its response was saved for review."
            )
        if time.monotonic() - started > MAX_WAIT_SECONDS:
            raise TimeoutError(
                f"Timed out waiting for job {job_id}. Its ID is saved; "
                "rerun the script to resume polling without resubmitting."
            )
        time.sleep(POLL_SECONDS)


def create_job(client: LlamaCloud, batch_path: Path) -> str:
    print("    Uploading batch file...", flush=True)
    uploaded = client.files.create(file=str(batch_path), purpose="extract")
    uploaded_data = dump_model(uploaded)
    file_id = uploaded_data.get("id") if isinstance(uploaded_data, dict) else getattr(uploaded, "id", None)
    if not file_id:
        raise RuntimeError("Upload completed but no uploaded file ID was returned.")

    configuration = {
        "data_schema": BatchEnrichment.model_json_schema(),
        "tier": TIER,
        "version": "latest",
        "system_prompt": SYSTEM_PROMPT,
    }

    print("    Creating extraction job...", flush=True)
    # create() creates a job but does not submit a second upload.
    job = client.extract.create(
        file_input=file_id,
        configuration=configuration,
    )
    job_id = get_job_id(job)
    if not job_id:
        job_data = dump_model(job)
        save_json(OUTPUT_DIR / "last_job_create_response.json", job_data)
        raise RuntimeError(
            "Extraction job was created but its ID could not be read. "
            "The response was saved; stop here and inspect it before retrying."
        )
    return str(job_id)


def rebuild_combined() -> int:
    combined: dict[str, dict[str, Any]] = {}
    for path in sorted(RESULT_DIR.glob("batch_*.json")):
        result = load_json(path)
        for row in result.get("results", []):
            chunk_id = row["chunk_id"]
            if chunk_id in combined:
                raise RuntimeError(f"Duplicate enrichment across batch files: {chunk_id}")
            combined[chunk_id] = row

    save_json(COMBINED_PATH, list(combined.values()))

    # Also create an enriched copy of children.json, leaving the original intact.
    if CHILDREN_PATH.exists():
        children = load_json(CHILDREN_PATH)
        enriched_children = []
        for child in children:
            copy = dict(child)
            row = combined.get(str(child.get("chunk_id", "")))
            if row:
                copy["enrichment"] = {
                    "title": row["title"],
                    "summary": row["summary"],
                    "keywords": row["keywords"],
                    "questions": row["questions"],
                }
            enriched_children.append(copy)
        save_json(OUTPUT_DIR / "children_with_enrichment.json", enriched_children)

    return len(combined)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run resumable NimbusDesk enrichment batches.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--limit", type=int, help="Process at most this many pending batches.")
    mode.add_argument("--all", action="store_true", help="Process every remaining batch.")
    args = parser.parse_args()

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Batch manifest not found: {MANIFEST_PATH}")
    if not CHILDREN_PATH.exists():
        raise FileNotFoundError(f"children.json not found: {CHILDREN_PATH}")

    manifest = load_json(MANIFEST_PATH)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = read_jobs()

    pending = []
    for entry in manifest["batches"]:
        batch_id = entry["batch_id"]
        if batch_id == "batch_001":
            continue  # Already completed separately; never submit again.
        result_path = RESULT_DIR / f"{batch_id}_enrichment.json"
        if result_path.exists():
            continue
        pending.append(entry)

    if not args.all and args.limit < 1:
        parser.error("--limit must be at least 1")

    selected = pending if args.all else pending[: args.limit]
    print(f"Total batches in manifest: {len(manifest['batches'])}")
    print("Batch 001: excluded (already completed)")
    print(f"Completed batch files already present: {len(manifest['batches']) - 1 - len(pending)}")
    print(f"Pending batches: {len(pending)}")
    print(f"This run will process: {len(selected)}")
    print(f"Tier: {TIER}")
    print("Original children.json will not be modified.\n")

    if not selected:
        print("No pending batches. Rebuilding combined enrichment outputs...")
        print(f"Total enriched records: {rebuild_combined()}")
        return 0

    client = LlamaCloud()
    for index, entry in enumerate(selected, start=1):
        batch_id = entry["batch_id"]
        batch_path = ROOT / entry["file"]
        result_path = RESULT_DIR / f"{batch_id}_enrichment.json"

        if not batch_path.exists():
            raise FileNotFoundError(f"Missing input batch file: {batch_path}")

        batch = load_json(batch_path)
        if batch.get("batch_id") != batch_id:
            raise ValueError(f"Batch ID mismatch in {batch_path}")
        if len(batch.get("children", [])) != int(entry["children"]):
            raise ValueError(f"Child count mismatch in {batch_path}")

        print(f"[{index}/{len(selected)}] {batch_id}: {len(batch['children'])} children", flush=True)

        job_record = jobs.get(batch_id)
        if job_record and job_record.get("job_id"):
            job_id = str(job_record["job_id"])
            print(f"    Resuming existing job {job_id}; no new upload.", flush=True)
        else:
            job_id = create_job(client, batch_path)
            jobs[batch_id] = {"job_id": job_id, "status": "SUBMITTED"}
            save_json(JOBS_PATH, jobs)
            print(f"    Saved job ID: {job_id}", flush=True)

        job = poll_existing_job(client, job_id)
        raw_result = extract_result(job)
        validated = validate_result(batch, raw_result)
        save_json(result_path, validated)

        jobs[batch_id]["status"] = "COMPLETED"
        jobs[batch_id]["result_file"] = str(result_path.relative_to(ROOT))
        save_json(JOBS_PATH, jobs)

        print(f"    Saved {len(validated['results'])} validated results.", flush=True)

    total = rebuild_combined()
    print("\nRun finished.")
    print(f"Validated enrichment records saved across batches: {total}")
    print(f"Combined output: {COMBINED_PATH}")
    print(f"Enriched child copy: {OUTPUT_DIR / 'children_with_enrichment.json'}")
    print(f"Job checkpoint: {JOBS_PATH}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Completed results and submitted job IDs are saved.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nSTOPPED SAFELY: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("Do not delete submitted_jobs.json. Restarting can resume saved job IDs.", file=sys.stderr)
        raise SystemExit(1)
