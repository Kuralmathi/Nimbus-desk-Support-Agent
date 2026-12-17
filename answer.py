"""Answer NimbusDesk questions from Pinecone-retrieved child chunks.

The answer model runs locally through Ollama. Pinecone is used only for a
read-only search; this script never upserts vectors or calls a hosted LLM.

From the project root in Windows CMD:
    .venv\\Scripts\\python.exe answer.py
    .venv\\Scripts\\python.exe answer.py --model llama3.2:3b
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import retrieve

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "llama3.2:3b"
MAX_CONTEXT_CHARS = 18000


def ollama_json(url: str, body: dict | None = None) -> dict:
    payload = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Accept": "application/json"}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=payload, headers=headers, method="GET" if body is None else "POST")
    try:
        with urlopen(request, timeout=300) as response:
            raw = response.read()
            return json.loads(raw.decode("utf-8")) if raw else {}
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1200]
        raise RuntimeError(f"Local Ollama returned HTTP {exc.code}: {detail}") from None
    except URLError as exc:
        raise RuntimeError(
            "Could not reach local Ollama at http://127.0.0.1:11434. "
            "Install/start Ollama, download a model, then rerun. "
            f"Details: {exc.reason}"
        ) from None


def load_list(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Required local context file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}.")
    return data


def normalized_version(value: object) -> str:
    return re.sub(r"^v", "", str(value or "").strip(), flags=re.IGNORECASE)


def refine_scoped_matches(matches: list[dict], child_by_id: dict, parent_by_id: dict,
                          scope: dict | None) -> list[dict]:
    """Apply exact product/version/error scope using local source text."""
    scope = scope or {}
    candidates = list(matches)
    product = str(scope.get("product") or "").strip().casefold()
    if product:
        filtered = []
        for match in candidates:
            child = child_by_id.get(match.get("id")) or {}
            metadata = match.get("metadata") or child.get("metadata") or {}
            product_value = str(metadata.get("product") or "").casefold()
            source = str(metadata.get("source_path") or metadata.get("source_file") or child.get("source_file") or "")
            text = str(metadata.get("search_text") or child.get("search_text") or "")
            if product_value == product or product in f"{source} {text}".casefold():
                filtered.append(match)
        candidates = filtered

    versions = scope.get("compare_product_versions")
    one_version = scope.get("product_version")
    if one_version:
        versions = [one_version]
    if isinstance(versions, list) and versions:
        expected_versions = {normalized_version(value).casefold() for value in versions}
        candidates = [
            match for match in candidates
            if normalized_version(
                (match.get("metadata") or {}).get("product_version")
                or ((child_by_id.get(match.get("id")) or {}).get("metadata") or {}).get("version")
            ).casefold() in expected_versions
        ]

    error_code = str(scope.get("error_code") or "").strip()
    if error_code:
        # Parent sections may discuss neighboring error codes. Match the code
        # in the retrieved child itself so adjacent procedures do not leak in.
        code = error_code.casefold()
        candidates = [
            match for match in candidates
            if code in {
                str(value).casefold()
                for value in ((match.get("metadata") or {}).get("error_codes") or [])
            }
            or code == str((match.get("metadata") or {}).get("error_code") or "").casefold()
            or code in str(
                (match.get("metadata") or {}).get("search_text")
                or (child_by_id.get(match.get("id")) or {}).get("search_text") or ""
            ).casefold()
        ]

    topic = str(scope.get("policy_topic") or "").casefold()
    if topic == "service_accounts":
        candidates = [
            match for match in candidates
            if "service-account-access" in str(
                (match.get("metadata") or {}).get("source_path")
                or (child_by_id.get(match.get("id")) or {}).get("source_file") or ""
            ).casefold()
        ]
    return candidates


def scope_needs_clarification(question: str, scope: dict | None) -> bool:
    """Don't demand commercial scope for global technical or universal questions."""
    scope = scope or {}
    if any(scope.get(key) for key in (
        "policy_topic", "product", "product_version", "compare_product_versions", "error_code"
    )):
        return False
    if str(scope.get("document_type") or "").casefold() == "memo":
        return False
    text = question.casefold()
    if re.search(r"\b(all|every|any)\b|imported|unverified|draft|approved memo|security-training|missing region metadata", text):
        return False
    return True


def is_universal_refund_question(question: str) -> bool:
    text = question.casefold()
    return ("refund" in text or "cash" in text) and any(term in text for term in ("outage", "all", "every", "100%"))


def retrieve_context(question: str, api_key: str, top_k: int, scope: dict | None = None,
                     retrieval_model=None, index_host: str | None = None) -> tuple[list[dict], bool, str]:
    interactive = scope is None
    region, plan, year = retrieve.infer_question_scope(question)
    if scope is None:
        region = input(f"Region [{region or 'any'}] (Enter to accept): ").strip() or region
        document_type = input("Document type (e.g. access_policy; Enter for any): ").strip()
        plan = input(f"Plan [{plan or 'any'}] (Enter to accept): ").strip() or plan
        year = input(f"Effective year [{year or 'any'}] (Enter to accept): ").strip() or year
    else:
        region = str(scope.get("region") or region or "")
        plan = str(scope.get("plan") or plan or "")
        year = str(scope.get("effective_year") or year or "")
        document_type = str(scope.get("document_type") or "")
    if interactive:
        scope = {"region": region, "plan": plan, "effective_year": year, "document_type": document_type}
        text = question.casefold()
        for product in ("SyncBridge", "SecureLogin", "AuditExport"):
            if product.casefold() in text:
                scope["product"] = product
                break
        versions = re.findall(r"\bv\d+(?:\.\d+){1,2}\b", question, flags=re.IGNORECASE)
        if versions:
            if re.search(r"\b(compare|between)\b", text) and len(set(versions)) > 1:
                scope["compare_product_versions"] = versions
            else:
                scope["product_version"] = versions[0]
        error_code = re.search(r"\b(?:E\d{2}|EX-\d{3}|SAML-\d{3})\b", question, flags=re.IGNORECASE)
        if error_code:
            scope["error_code"] = error_code.group(0)
        if "service account" in text or "service-account" in text:
            scope["policy_topic"] = "service_accounts"
        if re.search(r"\b(compare|between|change between)\b", text):
            compared_years = sorted(set(re.findall(r"\b20\d{2}\b", question)))
            if len(compared_years) > 1:
                scope["compare_years"] = compared_years
    if not year.isdigit() and year:
        raise ValueError("Effective year must be a four-digit year, such as 2026.")

    # Local processing artifacts are used when available. A hosted deployment
    # can instead use the source text and parent IDs stored in Pinecone metadata.
    children = load_list(retrieve.CHILD_PATH) if retrieve.CHILD_PATH.is_file() else []
    parents = load_list(retrieve.PARENT_PATH) if retrieve.PARENT_PATH.is_file() else []
    child_by_id = {item.get("chunk_id"): item for item in children}
    parent_by_id = {item.get("parent_id"): item for item in parents}
    if len(child_by_id) != len(children) or len(parent_by_id) != len(parents):
        raise ValueError("Local child or parent data contains missing or duplicate IDs.")

    if retrieval_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            retrieval_model = SentenceTransformer(retrieve.MODEL_NAME, device="cpu")
        except ImportError as exc:
            raise RuntimeError("sentence-transformers is not installed in this Python environment.") from exc
    if scope is None:
        print(f"Embedding the question locally with {retrieve.MODEL_NAME}...")
    queries = [question]
    if is_universal_refund_question(question):
        queries.append("service credit payout form cash refund credits applied future invoice monthly cap claim eligibility")
    vectors = retrieval_model.encode(queries, convert_to_numpy=True, normalize_embeddings=True)
    vector = vectors[0].astype(float).tolist()
    if tuple(vectors.shape) != (len(queries), retrieve.EXPECTED_DIMENSION):
        raise ValueError(f"Question embedding has unexpected shape: {vectors.shape}.")

    host = index_host or retrieve.get_index_host(api_key)
    body = {
        "vector": vector,
        "topK": max(top_k, 20) if (not region or not plan) else top_k,
        "includeMetadata": True,
        "includeValues": False,
    }
    active_scope = scope or {}
    metadata_filter = retrieve.build_filter(
        region,
        document_type,
        plan,
        year,
        product=str(active_scope.get("product") or ""),
        product_version=str(active_scope.get("product_version") or ""),
        error_code=str(active_scope.get("error_code") or ""),
        compare_product_versions=active_scope.get("compare_product_versions"),
    )
    compare_years = active_scope.get("compare_years")
    if not year and isinstance(compare_years, list) and compare_years:
        year_clause = {"effective_year": {"$in": [int(value) for value in compare_years]}}
        metadata_filter = {"$and": [metadata_filter, year_clause]} if metadata_filter else year_clause
    if metadata_filter:
        body["filter"] = metadata_filter
    if is_universal_refund_question(question):
        # Cash-refund questions need the governing commercial agreement and
        # policy-control memos, not unrelated regional access policies.
        type_clause = {"document_type": {"$in": ["sla", "memo"]}}
        body["filter"] = {"$and": [body["filter"], type_clause]} if body.get("filter") else type_clause
    result = retrieve.request_json(f"{host}/query", api_key, body)
    matches = result.get("matches", [])
    if len(queries) > 1:
        expanded_body = dict(body)
        expanded_body["vector"] = vectors[1].astype(float).tolist()
        expanded_matches = retrieve.request_json(f"{host}/query", api_key, expanded_body).get("matches", [])
        merged = {item.get("id"): item for item in matches if item.get("id")}
        for item in expanded_matches:
            vector_id = item.get("id")
            if vector_id and (vector_id not in merged or (item.get("score") or 0) > (merged[vector_id].get("score") or 0)):
                merged[vector_id] = item
        matches = sorted(merged.values(), key=lambda item: item.get("score") or 0, reverse=True)
    fallback_used = False
    if not matches and year:
        fallback_filter = retrieve.build_filter(
            region,
            "",
            plan,
            "",
            product=str(active_scope.get("product") or ""),
            product_version=str(active_scope.get("product_version") or ""),
            error_code=str(active_scope.get("error_code") or ""),
            compare_product_versions=active_scope.get("compare_product_versions"),
        )
        fallback_body = dict(body)
        if fallback_filter:
            fallback_body["filter"] = fallback_filter
        else:
            fallback_body.pop("filter", None)
        fallback = retrieve.request_json(f"{host}/query", api_key, fallback_body)
        matches = fallback.get("matches", [])
        fallback_used = bool(matches)

    matches = refine_scoped_matches(matches, child_by_id, parent_by_id, scope)

    is_compare_question = bool((scope or {}).get("compare_years") or (scope or {}).get("compare_product_versions")) or (
        re.search(r"\b(compare|change between|how did)\b", question.casefold())
        and len(set(re.findall(r"\b20\d{2}\b", question))) > 1
    )
    if not year and not fallback_used and not is_compare_question and scope_needs_clarification(question, scope):
        # Never let a language model combine facts from different editions of
        # a policy. Ask the user to choose the applicable year first.
        matching_years = sorted({
            str((match.get("metadata") or {}).get("effective_year"))
            for match in matches
            if (match.get("metadata") or {}).get("effective_year") is not None
        })
        if len(matching_years) > 1:
            print("\nThe matching documents include multiple policy years: " + ", ".join(matching_years) + ".")
            print("Please rerun the question and enter the applicable year at the Effective year prompt.")
            return [], False, "clarification"

    if not fallback_used and scope_needs_clarification(question, scope) and retrieve.ask_for_missing_scope(matches, region, plan):
        return [], False, "clarification"

    passages = []
    seen_parent_ids = set()
    for match in matches:
        metadata = match.get("metadata") or {}
        child = child_by_id.get(match.get("id")) or {}
        parent_id = child.get("parent_id") or metadata.get("parent_id") or ""
        parent = parent_by_id.get(parent_id) or {}
        child_text = (child.get("search_text") or metadata.get("search_text") or metadata.get("original_text") or "").strip()
        parent_text = (parent.get("original_text") or metadata.get("original_text") or child_text).strip()
        if not parent_id or not child_text:
            continue
        if parent_id in seen_parent_ids:
            continue
        source = (
            child.get("source_file") or parent.get("source_file")
            or metadata.get("source_path") or metadata.get("source_file") or "Unknown source"
        )
        page_start = child.get("page_start", parent.get("page_start", metadata.get("page")))
        page_end = child.get("page_end", parent.get("page_end", metadata.get("page_end", page_start)))
        page_label = str(page_start) if page_start == page_end else f"{page_start}-{page_end}"
        passages.append({
            "ref": len(passages) + 1,
            "score": match.get("score"),
            "child_id": match.get("id"),
            "parent_id": parent_id,
            "source": source,
            "pages": page_label,
            "child_text": child_text,
            "parent_text": parent_text,
            "parent_context_available": bool(parent.get("original_text")),
        })
        seen_parent_ids.add(parent_id)
        if len(passages) >= top_k:
            break
    return passages, fallback_used, "ready"


def format_evidence(passages: list[dict]) -> tuple[str, list[dict]]:
    blocks = []
    included = []
    used = 0
    for item in passages:
        block = (
            f"[{item['ref']}] Source: {item['source']} (pages {item['pages']}); "
            f"similarity {item['score']:.4f}\n"
            f"Source passage:\n{item['child_text']}"
        )
        if item.get("parent_context_available"):
            block += f"\nParent context:\n{item['parent_text']}"
        if used + len(block) > MAX_CONTEXT_CHARS:
            break
        blocks.append(block)
        included.append(item)
        used += len(block) + 2
    if not included:
        raise ValueError("The retrieved passages exceed the local model context limit.")
    return "\n\n".join(blocks), included


def generate_answer(question: str, evidence: str, model: str, ollama_url: str,
                    cross_year: bool) -> str:
    warning = (
        "The search used cross-year fallback. State clearly that these passages do not confirm "
        "the requested edition/year. " if cross_year else ""
    )
    system = (
        "You are NimbusDesk's document question-answering assistant. Answer only from the supplied "
        "evidence. Do not use outside knowledge or invent facts. If evidence is incomplete, say so "
        "and ask a concise follow-up when region, plan, product, or year matters. Preserve exact "
        "numbers, conditions, exclusions, and time zones. Do not invent a condition or infer an "
        "approval detail unless it appears explicitly in the evidence. If evidence says a condition "
        "is not stated, say that plainly. For multi-part questions, identify and answer each part. "
        "Check all supplied passages before saying a requirement is absent. Distinguish what starts "
        "a waiting-period clock from approvals or reviews required for the overall process. "
        "For claims about all customers, every outage, or a 100% refund, address that universal claim "
        "directly; do not infer that a credit means a cash refund. If a specific case needs region, "
        "plan, or year, ask for it after stating the general rule supported by evidence. "
        "Use only exact numeric citations that exist in the evidence labels, such as [1] or [4]. "
        "Never output placeholders such as [n]. Preserve literal commands exactly when the evidence "
        "provides a command line. Avoid generic caveats about scenarios the user did not ask about. "
        "Keep the answer to a few concise sentences or bullets, "
        "avoid repetition, and do not suggest unrelated documents or procedures."
    )
    prompt = (
        f"Question: {question}\n\n"
        f"Special instruction: {warning or 'No cross-year fallback was used.'}\n\n"
        f"Evidence passages:\n{evidence}\n\n"
        "Write a grounded answer using only the exact numeric citation labels shown in the evidence, "
        "such as [1] or [2]. If the evidence cannot answer the question, "
        "say what is missing instead of guessing."
    )
    response = ollama_json(
        f"{ollama_url.rstrip('/')}/api/chat",
        {"model": model, "stream": False, "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ], "options": {"temperature": 0.1}},
    )
    answer = (response.get("message") or {}).get("content", "").strip()
    if not answer:
        raise RuntimeError("The local answer model returned an empty response.")
    answer = re.sub(r"\s*\[n\]", "", answer, flags=re.IGNORECASE)
    return answer


def add_exact_source_commands(question: str, answer_text: str, passages: list[dict]) -> str:
    if not re.search(r"\b(command|procedure|steps?)\b", question, flags=re.IGNORECASE):
        return answer_text
    additions = []
    for item in passages:
        for line in (item.get("child_text") or "").splitlines():
            match = re.match(r"\s*Command:\s*(.+?)\s*$", line, flags=re.IGNORECASE)
            if match:
                command = match.group(1).strip()
                if command and command not in answer_text and command not in additions:
                    additions.append(f"`{command}` [{item['ref']}]")
    if additions:
        answer_text = answer_text.rstrip() + "\n\nExact command from the retrieved guide: " + "; ".join(additions)
    return answer_text


def add_missing_ordered_steps(question: str, answer_text: str, passages: list[dict]) -> str:
    if not re.search(r"\b(procedure|steps?|how should I|how do I)\b", question, flags=re.IGNORECASE):
        return answer_text
    for item in passages:
        text = item.get("parent_text", "")
        found = re.findall(
            r"Step\s+(\d+)\.\s*(.*?)(?=\s*Step\s+\d+\.|\s*Command:|\s*Python routing example:|$)",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        steps = [(number, re.sub(r"\s+", " ", content).strip()) for number, content in found]
        steps = [(number, content) for number, content in steps if content]
        if len(steps) < 2:
            continue
        # The source is the canonical ordered list. If the model omitted any
        # step, include the full list verbatim rather than guessing the gap.
        missing = any(content[:48].casefold() not in answer_text.casefold() for _, content in steps)
        if missing:
            lines = [f"{number}. {content}" for number, content in steps]
            answer_text = answer_text.rstrip() + "\n\nOrdered procedure from the guide:\n" + "\n".join(lines) + f" [{item['ref']}]"
        break
    return answer_text


def add_exact_error_meaning(question: str, answer_text: str, passages: list[dict]) -> str:
    if not re.search(r"\b(what does|what is|what causes|meaning of)\b", question, flags=re.IGNORECASE):
        return answer_text
    code_match = re.search(r"\b(?:E\d{2}|EX-\d{3}|SAML-\d{3})\b", question, flags=re.IGNORECASE)
    if not code_match:
        return answer_text
    code_text = code_match.group(0)
    code = re.escape(code_text)
    for item in passages:
        child_text = item.get("child_text", "")
        for sentence in re.split(r"(?<=[.!?])\s+", child_text):
            if re.search(rf"\b(?:Error\s+)?{code}\s+(?:indicates|means)\b", sentence, flags=re.IGNORECASE):
                if sentence.casefold() not in answer_text.casefold():
                    fact = f"{sentence.strip()} [{item['ref']}]"
                    answer_text = re.sub(
                        rf"(?i)(?:Note that )?the evidence does not provide (?:a specific )?(?:reason|meaning|cause)[^.]*\.",
                        "", answer_text,
                    ).strip()
                    return fact + "\n\n" + answer_text
                return answer_text
        # Sometimes the exact definition is represented by the approved
        # guide title rather than a sentence in the retrieved child passage.
        for line in child_text.splitlines():
            # Require spaces around a title separator so an executable flag
            # like ``--version`` can never be mistaken for the definition.
            title_match = re.search(rf"\b{code}\s+[-:–]\s+([^|\n]+)", line, flags=re.IGNORECASE)
            if title_match:
                meaning = title_match.group(1).strip().rstrip(".")
                fact = f"The guide identifies {code_text} as “{meaning}” [{item['ref']}]."
                answer_text = re.sub(
                    rf"(?i)(?:Note that )?the evidence does not provide (?:a specific )?(?:reason|meaning|cause)[^.]*\.",
                    "", answer_text,
                ).strip()
                answer_text = re.sub(
                    r"(?i)\s*Note that the evidence does not provide information on what to do if[^.]*\.",
                    "", answer_text,
                ).strip()
                return fact + "\n\n" + answer_text
    return answer_text


def main() -> int:
    parser = argparse.ArgumentParser(description="Answer one NimbusDesk question using retrieved sources and local Ollama.")
    parser.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL), help=f"Local Ollama model (default: {DEFAULT_MODEL})")
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL))
    parser.add_argument("--top-k", type=int, default=5, help="Maximum retrieved child passages (1-20).")
    args = parser.parse_args()
    if not 1 <= args.top_k <= 20:
        raise ValueError("--top-k must be between 1 and 20.")

    question = input("Ask a question about NimbusDesk documents: ").strip()
    if not question:
        raise ValueError("Enter a non-empty question.")
    api_key = os.environ.get("PINECONE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY is not set in this CMD window. Set it there and rerun.")

    passages, cross_year, state = retrieve_context(question, api_key, args.top_k)
    if state == "clarification":
        return 0
    if not passages:
        print("No matching source passages were found, so no answer was generated.")
        return 0
    evidence, cited_passages = format_evidence(passages)
    print(f"\nGenerating a grounded answer with local model {args.model}...\n")
    answer = generate_answer(question, evidence, args.model, args.ollama_url, cross_year)
    answer = add_exact_error_meaning(question, answer, cited_passages)
    answer = add_missing_ordered_steps(question, answer, cited_passages)
    answer = add_exact_source_commands(question, answer, cited_passages)
    print("ANSWER")
    print("------")
    print(answer)
    if cross_year:
        print("\nCaution: Search used cross-year guidance; verify the requested edition before applying it.")
    print("\nSOURCES")
    print("-------")
    for item in cited_passages:
        print(f"[{item['ref']}] {item['source']} (pages {item['pages']}) | child {item['child_id']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
