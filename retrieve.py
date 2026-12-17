r"""Search NimbusDesk's Pinecone child vectors and print their parent context.

Run from the NimbusDesk_RAG project root in Windows CMD:
    .venv\Scripts\python.exe retrieve.py

Requires PINECONE_API_KEY to be set in the same CMD window. The question is
embedded locally with the same MiniLM model used for the uploaded child chunks.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L6-v2"
INDEX_NAME = "nimbusdesk-mini-project"
EXPECTED_DIMENSION = 384
API_VERSION = "2025-10"
PROJECT_ROOT = Path(__file__).resolve().parent
PARENT_PATH = PROJECT_ROOT / "outputs" / "processed" / "parents.json"
CHILD_PATH = PROJECT_ROOT / "outputs" / "processed" / "enrichment" / "children_with_enrichment_final.json"
PINECONE_API = "https://api.pinecone.io"


def request_json(url: str, api_key: str, body: dict | None = None) -> dict:
    payload = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {
        "Api-Key": api_key,
        "Accept": "application/json",
        "X-Pinecone-Api-Version": API_VERSION,
    }
    if payload is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=payload, headers=headers, method="GET" if body is None else "POST")
    try:
        with urlopen(request, timeout=90) as response:
            data = response.read()
            return json.loads(data.decode("utf-8")) if data else {}
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1500]
        raise RuntimeError(f"Pinecone returned HTTP {exc.code}: {detail}") from None
    except URLError as exc:
        raise RuntimeError(
            f"Could not reach Pinecone host {urlsplit(url).hostname}: {exc.reason}"
        ) from None


def load_list(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Required local context file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}.")
    return data


def get_index_host(api_key: str) -> str:
    index_url = f"{PINECONE_API}/indexes/{quote(INDEX_NAME, safe='')}"
    index = request_json(index_url, api_key)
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


def build_filter(
    region: str = "",
    document_type: str = "",
    plan: str = "",
    effective_year: str = "",
    product: str = "",
    product_version: str = "",
    error_code: str = "",
    compare_product_versions: list[str] | None = None,
) -> dict | None:
    clauses = []
    if document_type:
        clauses.append({"document_type": {"$eq": document_type}})
    if region:
        region = region.upper()
        clauses.append({"$or": [{"region": {"$eq": region}}, {"region": {"$eq": "GLOBAL"}}]})
    if plan:
        clauses.append({"$or": [
            {"plan": {"$eq": plan}},
            {"plan": {"$eq": "All plans"}},
            {"plan": {"$exists": False}},
        ]})
    if effective_year:
        clauses.append({"effective_year": {"$eq": int(effective_year)}})
    if product:
        clauses.append({"product": {"$eq": product}})
    versions = compare_product_versions or ([product_version] if product_version else [])
    if versions:
        clauses.append({"product_version": {"$in": versions} if len(versions) > 1 else {"$eq": versions[0]}})
    if error_code:
        code = error_code.upper()
        clauses.append({"$or": [
            {"error_code": {"$eq": code}},
            {"error_codes": {"$in": [code]}},
        ]})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def infer_question_scope(question: str) -> tuple[str, str, str]:
    text = question.casefold()
    region = ""
    if re.search(r"\bapac\b|asia[ -]pacific", text):
        region = "APAC"
    elif re.search(r"\bemea\b", text):
        region = "EMEA"
    elif re.search(r"\bamericas\b|\bnorth america\b|\bsouth america\b", text):
        region = "AMERICAS"
    plan = ""
    if re.search(r"\bstandard\b", text):
        plan = "Standard"
    elif re.search(r"\benterprise\b", text):
        plan = "Enterprise"
    years = sorted(set(re.findall(r"\b20\d{2}\b", text)))
    effective_year = years[0] if len(years) == 1 else ""
    return region, plan, effective_year


def ask_for_missing_scope(matches: list[dict], region: str, plan: str) -> bool:
    regions = set()
    plans = set()
    pairs = set()
    for match in matches:
        metadata = match.get("metadata") or {}
        match_region = metadata.get("region")
        match_plan = metadata.get("plan")
        if match_region and match_region != "GLOBAL":
            regions.add(str(match_region))
        if match_plan:
            plans.add(str(match_plan))
        if match_region and match_region != "GLOBAL" and match_plan:
            pairs.add((str(match_region), str(match_plan)))

    missing = []
    if not region and len(regions) > 1:
        missing.append("region")
    if not plan and len(plans) > 1:
        missing.append("plan")
    if not missing:
        return False

    print("\nClarification needed before giving one policy-specific answer.")
    print("The matching documents vary by " + " and ".join(missing) + ".")
    print("Please specify: " + ", ".join(missing) + ".")
    if pairs:
        print("Available region/plan combinations:")
        for region_value, plan_value in sorted(pairs)[:12]:
            print(f" - {region_value} / {plan_value}")
    return True


def main() -> int:
    api_key = os.environ.get("PINECONE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY is not set in this CMD window. Set it there and rerun.")

    question = input("Ask a question about NimbusDesk documents: ").strip()
    if not question:
        raise ValueError("Enter a non-empty question.")

    inferred_region, inferred_plan, inferred_year = infer_question_scope(question)
    region = input("Region filter (e.g. APAC, EMEA, AMERICAS; Enter to infer from question): ").strip()
    document_type = input("Document type filter (e.g. access_policy; Enter for any): ").strip()
    plan = input("Plan filter (e.g. Standard, Enterprise; Enter to infer from question): ").strip()
    effective_year = input("Effective year filter (e.g. 2026; Enter to infer from question): ").strip()
    if not region:
        region = inferred_region
        if region:
            print(f"Using region from question: {region}")
    if not plan:
        plan = inferred_plan
        if plan:
            print(f"Using plan from question: {plan}")
    if not effective_year:
        effective_year = inferred_year
        if effective_year:
            print(f"Using year from question: {effective_year}")
    top_k_raw = input("Number of child matches [5]: ").strip()
    top_k = int(top_k_raw) if top_k_raw else 5
    if not 1 <= top_k <= 50:
        raise ValueError("Choose between 1 and 50 child matches.")

    children = load_list(CHILD_PATH)
    parents = load_list(PARENT_PATH)
    child_by_id = {item["chunk_id"]: item for item in children if isinstance(item.get("chunk_id"), str)}
    parent_by_id = {item["parent_id"]: item for item in parents if isinstance(item.get("parent_id"), str)}
    if len(child_by_id) != len(children):
        raise ValueError("The local enriched children file has missing or duplicate chunk IDs.")
    if len(parent_by_id) != len(parents):
        raise ValueError("The local parents file has missing or duplicate parent IDs.")

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("sentence-transformers is not installed in this Python environment.") from exc

    print(f"Loading {MODEL_NAME} and embedding your question locally...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    vector = model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )[0].astype(float).tolist()
    if len(vector) != EXPECTED_DIMENSION:
        raise ValueError(f"Question embedding has {len(vector)} dimensions; expected {EXPECTED_DIMENSION}.")

    host = get_index_host(api_key)
    scope_check_top_k = max(top_k, 20) if (not region or not plan) else top_k
    body = {
        "vector": vector,
        "topK": scope_check_top_k,
        "includeMetadata": True,
        "includeValues": False,
    }
    text = question.casefold()
    product = next((name for name in ("SyncBridge", "SecureLogin", "AuditExport") if name.casefold() in text), "")
    versions = re.findall(r"\bv\d+(?:\.\d+){1,2}\b", question, flags=re.IGNORECASE)
    product_version = versions[0] if versions and not re.search(r"\b(compare|between)\b", text) else ""
    compared_versions = versions if len(set(versions)) > 1 and re.search(r"\b(compare|between)\b", text) else None
    error_match = re.search(r"\b(?:E\d{2}|EX-\d{3}|SAML-\d{3})\b", question, flags=re.IGNORECASE)
    error_code = error_match.group(0).upper() if error_match else ""
    metadata_filter = build_filter(
        region, document_type, plan, effective_year,
        product=product,
        product_version=product_version,
        error_code=error_code,
        compare_product_versions=compared_versions,
    )
    if metadata_filter:
        body["filter"] = metadata_filter
    result = request_json(f"{host}/query", api_key, body)
    matches = result.get("matches", [])
    fallback_used = False
    if not matches and effective_year:
        # A missing historical edition may be explained by a later, global
        # routing memo. Search related scope guidance without the year/type
        # restriction; label it clearly so it is not treated as the old rule.
        fallback_body = dict(body)
        fallback_filter = build_filter(
            region, "", plan, "", product=product,
            product_version=product_version,
            error_code=error_code,
            compare_product_versions=compared_versions,
        )
        if fallback_filter:
            fallback_body["filter"] = fallback_filter
        else:
            fallback_body.pop("filter", None)
        fallback_result = request_json(f"{host}/query", api_key, fallback_body)
        matches = fallback_result.get("matches", [])
        fallback_used = bool(matches)
        if fallback_used:
            print(
                f"No exact match for {effective_year}. Showing cross-year scope guidance; "
                "it does not establish the requested year as policy."
            )
    if not matches:
        print("No matching child chunks found. Try removing filters or rephrasing the question.")
        return 0

    if not fallback_used and ask_for_missing_scope(matches, region, plan):
        return 0
    matches = matches[:top_k]

    print(f"\nFound {len(matches)} matching child chunk(s). Showing parent context:\n")
    shown_parents: set[str] = set()
    for rank, match in enumerate(matches, 1):
        chunk_id = match.get("id", "")
        child = child_by_id.get(chunk_id)
        if child is None:
            print(f"[{rank}] Pinecone returned an ID missing from local children: {chunk_id}")
            continue
        parent_id = child.get("parent_id", "")
        parent = parent_by_id.get(parent_id)
        if parent is None:
            print(f"[{rank}] No local parent found for {chunk_id}: {parent_id}")
            continue
        if parent_id in shown_parents:
            continue
        shown_parents.add(parent_id)

        metadata = child.get("metadata") or {}
        section_title = parent.get("section_title") or metadata.get("document_title") or "Untitled section"
        source_file = child.get("source_file") or parent.get("source_file", "Unknown source")
        page_start = parent.get("page_start")
        page_end = parent.get("page_end")
        page_range = str(page_start) if page_start == page_end else f"{page_start}-{page_end}"
        print(f"[{rank}] Similarity score: {match.get('score', 0):.4f}")
        print(f"    Document: {metadata.get('document_title', section_title)}")
        print(f"    Section:  {section_title}")
        print(f"    Source:   {source_file} (pages {page_range})")
        print(f"    Child ID: {chunk_id}")
        print(f"    Parent ID:{parent_id}")
        if fallback_used:
            print("    Note: Cross-year guidance only; verify the requested edition before applying it.")
        print(f"    Matching child text:\n{child.get('search_text', '').strip()}")
        print(f"    Parent context:\n{parent.get('original_text', '').strip()}\n")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
