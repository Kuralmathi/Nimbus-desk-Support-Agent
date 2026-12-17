"""
Consolidate NimbusDesk RAG enrichment results.

Run from the NimbusDesk_RAG project root:
    .venv\Scripts\python.exe consolidate_enrichment.py

This script:
- Reads the original children.json (never modifies it).
- Reads all_enrichments.json (the 870 runner records).
- Adds the separately saved Batch 001 result (25 records).
- Checks for missing/duplicate/unexpected chunk IDs.
- Writes a final consolidated enrichment file and a final enriched child copy.
"""

import json
import sys
from pathlib import Path

ROOT = Path.cwd()
PROCESSED = ROOT / "outputs" / "processed"
ENRICHMENT_DIR = PROCESSED / "enrichment"

CHILDREN_PATH = PROCESSED / "children.json"
RUNNER_ENRICHMENTS_PATH = ENRICHMENT_DIR / "all_enrichments.json"
BATCH001_PATH = PROCESSED / "enrichment_test" / "batch_001_enrichment.json"

FINAL_ENRICHMENTS_PATH = ENRICHMENT_DIR / "all_enrichments_final.json"
FINAL_CHILDREN_PATH = ENRICHMENT_DIR / "children_with_enrichment_final.json"
REPORT_PATH = ENRICHMENT_DIR / "consolidation_validation.json"


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def find_records_with_chunk_id(obj):
    """Recursively collect enrichment-shaped dictionaries."""
    found = []
    if isinstance(obj, dict):
        if isinstance(obj.get("chunk_id"), str) and obj["chunk_id"].strip():
            if all(k in obj for k in ("title", "summary", "keywords", "questions")):
                found.append(obj)
        for value in obj.values():
            found.extend(find_records_with_chunk_id(value))
    elif isinstance(obj, list):
        for value in obj:
            found.extend(find_records_with_chunk_id(value))
    return found


def find_child_records(obj):
    """Recursively locate source child records from children.json."""
    found = []
    if isinstance(obj, dict):
        if (
            isinstance(obj.get("chunk_id"), str)
            and ("original_text" in obj or "search_text" in obj)
            and "parent_id" in obj
        ):
            found.append(obj)
        else:
            for value in obj.values():
                found.extend(find_child_records(value))
    elif isinstance(obj, list):
        for value in obj:
            found.extend(find_child_records(value))
    return found


def main():
    print("Loading source children and enrichment outputs...")
    source_children_json = load_json(CHILDREN_PATH)
    runner_json = load_json(RUNNER_ENRICHMENTS_PATH)
    batch001_json = load_json(BATCH001_PATH)

    source_children = find_child_records(source_children_json)
    runner_records = find_records_with_chunk_id(runner_json)
    batch001_records = find_records_with_chunk_id(batch001_json)

    if not source_children:
        raise ValueError("Could not locate child records in children.json.")
    if not runner_records:
        raise ValueError("Could not locate enrichment records in all_enrichments.json.")
    if not batch001_records:
        raise ValueError("Could not locate enrichment records in Batch 001 output.")

    all_records = runner_records + batch001_records

    # Count duplicates before building the final lookup.
    counts = {}
    for record in all_records:
        cid = record["chunk_id"]
        counts[cid] = counts.get(cid, 0) + 1
    duplicate_ids = sorted(cid for cid, count in counts.items() if count > 1)

    source_ids = [child["chunk_id"] for child in source_children]
    source_id_set = set(source_ids)
    enrichment_id_set = set(counts)

    missing_ids = sorted(source_id_set - enrichment_id_set)
    unexpected_ids = sorted(enrichment_id_set - source_id_set)

    # Use the first record for lookup; duplicates are still reported as validation failures.
    enrichment_by_id = {}
    for record in all_records:
        enrichment_by_id.setdefault(record["chunk_id"], record)

    enriched_children = []
    for child in source_children:
        item = dict(child)
        enrichment = enrichment_by_id.get(child["chunk_id"])
        if enrichment is not None:
            item["enrichment"] = {
                "title": enrichment["title"],
                "summary": enrichment["summary"],
                "keywords": enrichment["keywords"],
                "questions": enrichment["questions"],
            }
        enriched_children.append(item)

    report = {
        "source_child_count": len(source_children),
        "unique_source_chunk_ids": len(source_id_set),
        "runner_enrichment_records": len(runner_records),
        "batch_001_enrichment_records": len(batch001_records),
        "total_enrichment_records": len(all_records),
        "unique_enrichment_chunk_ids": len(enrichment_id_set),
        "missing_chunk_ids": missing_ids,
        "unexpected_chunk_ids": unexpected_ids,
        "duplicate_chunk_ids": duplicate_ids,
        "all_children_enriched": not missing_ids and not unexpected_ids and not duplicate_ids
            and len(source_children) == len(source_id_set),
        "original_children_json_modified": False,
    }

    ENRICHMENT_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_ENRICHMENTS_PATH.write_text(
        json.dumps(
            {"total_records": len(all_records), "results": all_records},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    FINAL_CHILDREN_PATH.write_text(
        json.dumps(enriched_children, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nCONSOLIDATION REPORT")
    print("--------------------")
    print(f"Source child records:          {len(source_children)}")
    print(f"Runner enrichment records:     {len(runner_records)}")
    print(f"Batch 001 enrichment records:  {len(batch001_records)}")
    print(f"Total enrichment records:      {len(all_records)}")
    print(f"Unique enrichment chunk IDs:   {len(enrichment_id_set)}")
    print(f"Missing IDs:                   {len(missing_ids)}")
    print(f"Unexpected IDs:                {len(unexpected_ids)}")
    print(f"Duplicate IDs:                 {len(duplicate_ids)}")
    print(f"All children enriched:         {report['all_children_enriched']}")
    print(f"\nFinal enrichment: {FINAL_ENRICHMENTS_PATH}")
    print(f"Final enriched children: {FINAL_CHILDREN_PATH}")
    print(f"Validation report: {REPORT_PATH}")

    if missing_ids:
        print("\nMissing chunk IDs:")
        for cid in missing_ids:
            print(" -", cid)
    if unexpected_ids:
        print("\nUnexpected chunk IDs:")
        for cid in unexpected_ids:
            print(" -", cid)
    if duplicate_ids:
        print("\nDuplicate chunk IDs:")
        for cid in duplicate_ids:
            print(" -", cid)

    if not report["all_children_enriched"]:
        print("\nVALIDATION FAILED: review the report before generating embeddings.")
        sys.exit(2)

    print("\nVALIDATION PASSED: all source children have exactly one enrichment record.")


if __name__ == "__main__":
    main()
