"""Local Gradio interface for NimbusDesk_RAG.

Run from the NimbusDesk_RAG project folder after installing Gradio:
    .venv\\Scripts\\python.exe gradio_app.py

The page binds to 127.0.0.1, does not create a public share link, and calls
the existing answer.py script for read-only Pinecone search and local Ollama.
"""

from __future__ import annotations

import os
import re
import sys
import threading
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import gradio as gr
import answer as answer_engine
import retrieve as retrieval

PROJECT_ROOT = Path(__file__).resolve().parent
ANSWER_SCRIPT = PROJECT_ROOT / "answer.py"
MAX_QUESTION_CHARS = 5000
_RETRIEVAL_MODEL = None
_INDEX_HOST = None
_RUNTIME_LOCK = threading.Lock()


def get_runtime(api_key: str):
    """Load reusable retrieval resources once for this Gradio server process."""
    global _RETRIEVAL_MODEL, _INDEX_HOST
    with _RUNTIME_LOCK:
        if _RETRIEVAL_MODEL is None:
            from sentence_transformers import SentenceTransformer
            _RETRIEVAL_MODEL = SentenceTransformer(retrieval.MODEL_NAME, device="cpu")
        if _INDEX_HOST is None:
            _INDEX_HOST = retrieval.get_index_host(api_key)
    return _RETRIEVAL_MODEL, _INDEX_HOST


def make_scope(question: str, region: str, document_type: str, plan: str, year: str) -> dict:
    """Match answer.py's interactive scope inference without command-line prompts."""
    inferred_region, inferred_plan, inferred_year = retrieval.infer_question_scope(question)
    scope = {
        "region": region or inferred_region,
        "document_type": document_type,
        "plan": plan or inferred_plan,
        "effective_year": year or inferred_year,
    }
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
    return scope


def split_answer_output(output: str) -> tuple[str, str]:
    """Keep answer.py's answer and citations; hide its interactive CLI prompts."""
    output = output.replace("\r\n", "\n").replace("\r", "\n").strip()
    source_match = re.search(r"(?m)^SOURCES\s*\n[-=]+\s*$", output)
    if source_match:
        body = output[:source_match.start()].strip()
        source_text = output[source_match.end():].strip()
    else:
        body, source_text = output, ""

    answer_match = re.search(r"(?m)^ANSWER\s*\n[-=]+\s*$", body)
    if answer_match:
        body = body[answer_match.end():].strip()
    else:
        # Scope clarifications and evidence gaps do not always use ANSWER.
        response_match = re.search(
            r"(?m)^(?:Clarification needed|The matching documents|I could not find|"
            r"I couldn't find|Insufficient evidence|No matching documents)",
            body,
            flags=re.IGNORECASE,
        )
        if response_match:
            body = body[response_match.start():].strip()

    return body or "No answer text was returned.", source_text


def format_sources(source_text: str) -> str:
    lines = [line.strip() for line in source_text.splitlines() if line.strip()]
    if not lines:
        return "No source list was returned for this response."
    formatted = []
    for line in lines:
        match = re.match(r"^\[(\d+)\]\s*(.*)$", line)
        if match:
            formatted.append(f"- **[{match.group(1)}]** {match.group(2)}")
        else:
            formatted.append(line)
    return "\n\n".join(formatted)


def ask_nimbusdesk(
    question: str,
    region: str,
    document_type: str,
    plan: str,
    year: str,
    top_k: int,
) -> tuple[str, str, str, str]:
    question = (question or "").strip()
    if not question:
        return "", "", "", "Enter a question to begin."
    if len(question) > MAX_QUESTION_CHARS:
        return "", "", "", "Keep the question under 5,000 characters."

    region_value = "" if region in (None, "Any") else str(region)
    type_values = {
        "Any": "",
        "Access policy": "access_policy",
        "Service agreement (SLA)": "sla",
        "Support guide": "support_guide",
        "Internal memo": "memo",
    }
    type_value = type_values.get(str(document_type), "")
    plan_value = "" if plan in (None, "Any") else str(plan)
    year_value = (year or "").strip()
    if year_value and not re.fullmatch(r"20\d{2}", year_value):
        return "", "", "", "Enter a four-digit year, such as 2026."
    if int(top_k) not in (5, 10, 20):
        return "", "", "", "Choose 5, 10, or 20 passages."
    if not ANSWER_SCRIPT.is_file():
        return "", "", "", "answer.py is missing from the NimbusDesk project folder."

    scope = make_scope(question, region_value, type_value, plan_value, year_value)
    selected_filters = []
    for label, value in (
        ("Region", scope.get("region")),
        ("Document type", scope.get("document_type")),
        ("Plan", scope.get("plan")),
        ("Effective year", scope.get("effective_year")),
    ):
        selected_filters.append(f"**{label}:** {value or 'Any'}")
    if scope.get("product"):
        selected_filters.append(f"**Product:** {scope['product']}")
    if scope.get("product_version"):
        selected_filters.append(f"**Product version:** {scope['product_version']}")
    if scope.get("error_code"):
        selected_filters.append(f"**Error code:** {scope['error_code']}")
    if scope.get("compare_years"):
        selected_filters.append(f"**Compared years:** {', '.join(scope['compare_years'])}")
    context = (
        f"**Question**\n\n> {question}\n\n"
        f"**Filters**\n\n{' · '.join(selected_filters)} · **Passages:** {int(top_k)}"
    )

    try:
        api_key = os.environ.get("PINECONE_API_KEY", "").strip()
        retrieval_model, index_host = get_runtime(api_key)
        captured = StringIO()
        with redirect_stdout(captured):
            passages, cross_year, state = answer_engine.retrieve_context(
                question,
                api_key,
                int(top_k),
                scope=scope,
                retrieval_model=retrieval_model,
                index_host=index_host,
            )
        if state == "clarification":
            clarification = captured.getvalue().strip() or "Please add the missing policy scope, such as region, plan, or year."
            return context, clarification, "", "More context is needed before answering."
        if not passages:
            return context, "No matching source passages were found, so no answer was generated.", "", "No evidence found."

        evidence, cited_passages = answer_engine.format_evidence(passages)
        model = os.environ.get("OLLAMA_MODEL", answer_engine.DEFAULT_MODEL)
        ollama_url = os.environ.get("OLLAMA_URL", answer_engine.DEFAULT_OLLAMA_URL)
        answer_text = answer_engine.generate_answer(question, evidence, model, ollama_url, cross_year)
        answer_text = answer_engine.add_exact_error_meaning(question, answer_text, cited_passages)
        answer_text = answer_engine.add_missing_ordered_steps(question, answer_text, cited_passages)
        answer_text = answer_engine.add_exact_source_commands(question, answer_text, cited_passages)
        source_text = "\n".join(
            f"[{item['ref']}] {item['source']} (pages {item['pages']}) | child {item['child_id']}"
            for item in cited_passages
        )
        if cross_year:
            answer_text += "\n\nCaution: Search used cross-year guidance; verify the requested edition before applying it."
        return context, answer_text, format_sources(source_text), "Answer ready. The retrieval model stays loaded while this app is running."
    except Exception as exc:
        return context, "", "", f"Could not prepare an answer: {str(exc)[:2500]}"


def build_app() -> gr.Blocks:
    theme = gr.themes.Soft(primary_hue="blue", secondary_hue="slate", neutral_hue="slate")
    with gr.Blocks(title="NimbusDesk Help", theme=theme) as demo:
        gr.Markdown(
            "# NimbusDesk Help\n"
            "Ask about the indexed support documents. Answers use a local model; Pinecone search is read-only."
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=310):
                gr.Markdown("### Ask a question\nSet only the filters you know; the answer panel will keep your choices beside the result.")
                question = gr.Textbox(
                    label="Your question",
                    placeholder="For example: How long is the APAC Standard recovery wait in 2026?",
                    lines=5,
                    max_lines=8,
                )
                with gr.Row():
                    region = gr.Dropdown(
                        label="Region", choices=["Any", "APAC", "EMEA", "AMERICAS"], value="Any"
                    )
                    plan = gr.Dropdown(
                        label="Plan", choices=["Any", "Standard", "Enterprise"], value="Any"
                    )
                document_type = gr.Dropdown(
                    label="Document type",
                    choices=["Any", "Access policy", "Service agreement (SLA)", "Support guide", "Internal memo"],
                    value="Any",
                )
                year = gr.Textbox(label="Effective year", placeholder="Any year, or e.g. 2026", max_lines=1)
                with gr.Accordion("Advanced options", open=False):
                    top_k = gr.Dropdown(label="Passages to consider", choices=[5, 10, 20], value=10)
                submit = gr.Button("Ask NimbusDesk", variant="primary")
                gr.Markdown("Answers may need verification. Use the sources to check important details.")

            with gr.Column(scale=2, min_width=420):
                gr.Markdown("## Response")
                context_output = gr.Markdown("Your question and selected filters will appear here.")
                answer_output = gr.Markdown("Your answer will appear here.")
                with gr.Accordion("Source passages", open=True):
                    sources_output = gr.Markdown("Sources will appear here.")
                status_output = gr.Markdown("")

        inputs = [question, region, document_type, plan, year, top_k]
        outputs = [context_output, answer_output, sources_output, status_output]
        submit.click(ask_nimbusdesk, inputs=inputs, outputs=outputs)
        question.submit(ask_nimbusdesk, inputs=inputs, outputs=outputs)
    return demo


def main() -> int:
    if not os.environ.get("PINECONE_API_KEY", "").strip():
        raise RuntimeError("PINECONE_API_KEY is not set in this CMD window.")
    app = build_app()
    # Bind to this computer only; never create a public Gradio share link.
    app.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        share=False,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
