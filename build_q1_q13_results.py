"""Build the requirement's Q1–Q13 retrieval-results table from an evaluation report."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "outputs" / "processed" / "embeddings" / "retrieval_evaluation.json"
DESTINATION = ROOT / "outputs" / "Q1-Q13_results.md"


def esc(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def main() -> int:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    details = [item for item in report.get("details", []) if item.get("id") in {f"Q{i:02d}" for i in range(1, 14)}]
    details.sort(key=lambda item: int(item["id"][1:]))
    if [item["id"] for item in details] != [f"Q{i:02d}" for i in range(1, 14)]:
        raise ValueError("The evaluation report must contain Q01 through Q13.")

    lines = [
        "# Q1–Q13 Retrieval Results",
        "",
        f"**Evaluation:** {report.get('question_count')} questions, top-K {report.get('top_k')}, model `{report.get('model')}`. Retrieval evidence and clarification behavior are evaluated; generated-answer correctness is not.",
        "",
        "| ID | Question | Actual Pinecone filter | Expected evidence/pages | Retrieved evidence with chunk → parent | Result |",
        "|---|---|---|---|---|---|",
    ]
    for item in details:
        query_filter = item.get("query_filter") or {}
        actual_filter = json.dumps(query_filter, ensure_ascii=False, separators=(",", ":")) if query_filter else "none"
        expected = [
            f"{e['source_file']} p.{','.join(map(str, e.get('pages', [])))}"
            for e in item.get("expected_evidence", [])
        ] or ["None (unsupported scope; abstention expected)"]
        found = []
        matches = item.get("top_matches", [])
        for evidence in item.get("found_evidence", []):
            source = evidence["source_file"]
            pages = set(evidence.get("pages", []))
            candidates = [m for m in matches if m.get("source_file") == source and (not pages or m.get("page_start") in pages or m.get("page_end") in pages)]
            if candidates:
                match = candidates[0]
                found.append(f"{source} p.{match.get('page_start')} `{match.get('id')}` → `{match.get('parent_id')}`")
            else:
                found.append(f"{source} p.{','.join(map(str, evidence.get('pages', [])))} (ID not recorded)")
        if not found:
            found = ["No expected passage found in top-K"]

        if item.get("expected_behavior") == "clarify":
            result = f"Clarification {'triggered' if item.get('clarification_triggered') else 'not triggered'}; evidence {item.get('evidence_hit_count')}/{item.get('evidence_total')}"
        elif item.get("expected_behavior") == "insufficient_evidence" and not item.get("expected_evidence"):
            result = "Expected abstention; verify zero matches under version/error hard filters"
        elif item.get("evidence_hit_at_k") is True:
            result = f"PASS — evidence {item.get('evidence_hit_count')}/{item.get('evidence_total')}"
        else:
            result = f"MISS — evidence {item.get('evidence_hit_count')}/{item.get('evidence_total')}"

        cells = [item["id"], item.get("question", ""), actual_filter, "<br>".join(expected), "<br>".join(found), result]
        lines.append("| " + " | ".join(esc(value) for value in cells) + " |")

    lines.extend([
        "",
        "## Interpretation",
        "",
        "This table reflects the report saved at the time it was generated. Q1–Q13 retrieval evidence does not measure answer-generation quality. For Q11, verify the refreshed report records a product/version/error filter and returns zero matches before treating the unsupported version as a hard-filter pass.",
        "",
    ])
    DESTINATION.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {DESTINATION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
