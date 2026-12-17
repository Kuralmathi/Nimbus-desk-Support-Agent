"""Hosted Streamlit interface for NimbusDesk RAG."""

from __future__ import annotations

import os
import re
from contextlib import redirect_stdout
from io import StringIO

import streamlit as st

import answer as answer_engine
import retrieve


DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
MAX_QUESTION_CHARS = 5000


def secret_value(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name, default)
    except Exception:
        value = default
    return str(value or os.environ.get(name, default)).strip()


@st.cache_resource(show_spinner="Loading the retrieval model…")
def get_runtime(api_key: str):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(retrieve.MODEL_NAME, device="cpu")
    host = retrieve.get_index_host(api_key)
    return model, host


def make_scope(question: str, region: str, document_type: str, plan: str, year: str) -> dict:
    inferred_region, inferred_plan, inferred_year = retrieve.infer_question_scope(question)
    scope = {
        "region": "" if region == "Any" else region,
        "document_type": {
            "Any": "",
            "Access policy": "access_policy",
            "Service agreement (SLA)": "sla",
            "Support guide": "support_guide",
            "Internal memo": "memo",
        }.get(document_type, ""),
        "plan": "" if plan == "Any" else plan,
        "effective_year": year.strip() or "",
    }
    scope["region"] = scope["region"] or inferred_region
    scope["plan"] = scope["plan"] or inferred_plan
    scope["effective_year"] = scope["effective_year"] or inferred_year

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
        years = sorted(set(re.findall(r"\b20\d{2}\b", question)))
        if len(years) > 1:
            scope["compare_years"] = years
    return scope


def call_groq(question: str, evidence: str, cross_year: bool, api_key: str, model: str) -> str:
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
        "a waiting-period clock from approvals or reviews required for the overall process. For claims "
        "about all customers, every outage, or a 100% refund, address that universal claim directly; "
        "do not infer that a credit means a cash refund. Use only exact numeric citations that exist "
        "in the evidence, such as [1] or [4]. Never output placeholders such as [n]. Preserve literal "
        "commands exactly when the evidence provides a command line. Avoid generic caveats about "
        "scenarios the user did not ask about. Keep the answer concise and do not suggest unrelated "
        "documents or procedures."
    )
    prompt = (
        f"Question: {question}\n\nSpecial instruction: {warning or 'No cross-year fallback was used.'}\n\n"
        f"Evidence passages:\n{evidence}\n\n"
        "Write a grounded answer using only the exact citation labels shown. If the evidence cannot "
        "answer the question, say what is missing instead of guessing."
    )
    try:
        from groq import APIConnectionError, APIStatusError, Groq

        client = Groq(api_key=api_key, timeout=120, max_retries=0)
        result = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            max_completion_tokens=1200,
        )
    except ImportError as exc:
        raise RuntimeError("The Groq client is missing. Redeploy after installing requirements.txt.") from exc
    except APIStatusError as exc:
        detail = exc.response.text[:1200] if exc.response is not None else str(exc)
        if exc.status_code == 429:
            raise RuntimeError("The hosted model's rate limit was reached. Try again later.") from None
        if exc.status_code == 403 and "1010" in detail:
            raise RuntimeError(
                "Groq's Cloudflare security check denied this request (Error 1010). "
                "The app now uses Groq's official Python client. If the error continues after redeploying, "
                "contact Groq support and include the Cloudflare Ray ID shown in the error."
            ) from None
        raise RuntimeError(f"Hosted model returned HTTP {exc.status_code}: {detail}") from None
    except APIConnectionError as exc:
        raise RuntimeError(f"Could not connect to Groq: {exc}") from None
    choices = result.choices or []
    answer_text = str(choices[0].message.content or "").strip() if choices else ""
    answer_text = re.sub(r"\s*\[n\]", "", answer_text, flags=re.IGNORECASE)
    if not answer_text:
        raise RuntimeError("The hosted answer model returned an empty response.")
    return answer_text


def format_sources(source_text: str) -> str:
    lines = [line.strip() for line in source_text.splitlines() if line.strip()]
    if not lines:
        return "No source list was returned for this response."
    return "\n\n".join(
        f"- **[{match.group(1)}]** {match.group(2)}" if (match := re.match(r"^\[(\d+)\]\s*(.*)$", line)) else line
        for line in lines
    )


def run_question(question: str, region: str, doc_type: str, plan: str, year: str, top_k: int):
    question = (question or "").strip()
    if not question:
        raise ValueError("Enter a question to begin.")
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError("Keep the question under 5,000 characters.")
    year = year.strip()
    if year and not re.fullmatch(r"20\d{2}", year):
        raise ValueError("Enter a four-digit year, such as 2026.")

    pinecone_key = secret_value("PINECONE_API_KEY")
    groq_key = secret_value("GROQ_API_KEY")
    model_name = secret_value("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    if not pinecone_key:
        raise ValueError("Add PINECONE_API_KEY in Streamlit app Secrets.")
    if not groq_key:
        raise ValueError("Add GROQ_API_KEY in Streamlit app Secrets.")

    scope = make_scope(question, region, doc_type, plan, year)
    retrieval_model, index_host = get_runtime(pinecone_key)
    captured = StringIO()
    with redirect_stdout(captured):
        passages, cross_year, state = answer_engine.retrieve_context(
            question, pinecone_key, int(top_k), scope=scope,
            retrieval_model=retrieval_model, index_host=index_host,
        )
    if state == "clarification":
        return scope, captured.getvalue().strip() or "Please specify the missing policy scope.", "", "More context is needed before answering."
    if not passages:
        return scope, "No matching source passages were found, so no answer was generated.", "", "No evidence found."

    evidence, cited_passages = answer_engine.format_evidence(passages)
    response = call_groq(question, evidence, cross_year, groq_key, model_name)
    response = answer_engine.add_exact_error_meaning(question, response, cited_passages)
    response = answer_engine.add_missing_ordered_steps(question, response, cited_passages)
    response = answer_engine.add_exact_source_commands(question, response, cited_passages)
    sources = "\n".join(
        f"[{item['ref']}] {item['source']} (pages {item['pages']}) | child {item['child_id']}"
        for item in cited_passages
    )
    if cross_year:
        response += "\n\nCaution: Search used cross-year guidance; verify the requested edition before applying it."
    return scope, response, format_sources(sources), "Answer ready. Retrieval uses Pinecone; answer generation uses the hosted model."


def main() -> None:
    st.set_page_config(page_title="NimbusDesk Support Agent", page_icon="🧭", layout="wide")
    st.title("NimbusDesk Support Agent")
    st.caption("Ask questions about the indexed NimbusDesk documents. Answers include source passages.")

    with st.sidebar:
        st.header("Ask a question")
        with st.form("question_form"):
            question = st.text_area("Your question", height=120, placeholder="For example: What is the SyncBridge v2.1 E03 procedure?")
            region = st.selectbox("Region", ["Any", "APAC", "EMEA", "AMERICAS"])
            doc_type = st.selectbox("Document type", ["Any", "Access policy", "Service agreement (SLA)", "Support guide", "Internal memo"])
            plan = st.selectbox("Plan", ["Any", "Standard", "Enterprise"])
            year = st.text_input("Effective year", placeholder="Any year, or e.g. 2026")
            top_k = st.select_slider("Passages to consider", options=[5, 10, 20], value=10)
            submitted = st.form_submit_button("Ask NimbusDesk", type="primary", use_container_width=True)

    if submitted:
        with st.spinner("Searching sources and preparing a grounded answer…"):
            try:
                scope, response, sources, status = run_question(question, region, doc_type, plan, year, top_k)
                st.session_state["result"] = (question, scope, response, sources, status, top_k)
            except Exception as exc:
                st.session_state["error"] = str(exc)
                st.session_state.pop("result", None)

    if "error" in st.session_state:
        st.error(st.session_state.pop("error"))
    if "result" not in st.session_state:
        st.info("Enter a question and choose any filters you know.")
        return

    last_question, scope, response, sources, status, used_top_k = st.session_state["result"]
    left, right = st.columns([1.05, 1.6], gap="large")
    with left:
        st.subheader("Question and filters")
        st.markdown(f"> {last_question}")
        st.write(f"**Region:** {scope.get('region') or 'Any'}")
        st.write(f"**Document type:** {scope.get('document_type') or 'Any'}")
        st.write(f"**Plan:** {scope.get('plan') or 'Any'}")
        st.write(f"**Effective year:** {scope.get('effective_year') or 'Any'}")
        if scope.get("product"):
            st.write(f"**Product:** {scope['product']}")
        if scope.get("product_version"):
            st.write(f"**Product version:** {scope['product_version']}")
        if scope.get("error_code"):
            st.write(f"**Error code:** {scope['error_code']}")
        st.write(f"**Passages:** {used_top_k}")
    with right:
        st.subheader("Answer")
        st.markdown(response)
        st.caption(status)
        with st.expander("Source passages", expanded=True):
            st.markdown(sources or "No evidence found.")
        st.caption("The app is public. Do not enter confidential or personal information.")


if __name__ == "__main__":
    main()
