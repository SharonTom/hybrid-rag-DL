"""Minimal Hybrid RAG UI (Phase 5, Step 17): question, answer, citations, documents.

Run the API first, then:
    uv run streamlit run ui/streamlit_app.py

Set HYBRID_RAG_API_URL if the API isn't on http://127.0.0.1:8000.
The UI only talks to the API and never sees provider keys.
"""

import os

import httpx
import streamlit as st

API_URL = os.environ.get("HYBRID_RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")
# Link the browser uses to open PDFs; can differ from API_URL behind Docker.
PUBLIC_API_URL = os.environ.get("HYBRID_RAG_PUBLIC_API_URL", API_URL).rstrip("/")

st.set_page_config(page_title="Hybrid RAG", page_icon="📄", layout="centered")
st.title("Hybrid RAG")


@st.cache_data(ttl=30, show_spinner=False)
def load_documents():
    response = httpx.get(f"{API_URL}/api/documents", timeout=10)
    response.raise_for_status()
    return response.json()


def ask(question, document_id):
    payload = {"question": question}
    if document_id:
        payload["document_id"] = document_id
    response = httpx.post(f"{API_URL}/api/chat", json=payload, timeout=120)
    if response.status_code != 200:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text
        raise RuntimeError(f"{response.status_code}: {detail}")
    return response.json()


def pdf_link(document_id, page):
    return f"{PUBLIC_API_URL}/api/documents/{document_id}/file#page={page}"


try:
    documents = load_documents()
except Exception as exc:  # API down or still indexing
    documents = []
    st.error(f"Can't reach the API at {API_URL}. Is it running? ({exc})")

scope_options = {"All documents": None} | {
    d["filename"]: d["document_id"] for d in documents
}

with st.form("ask"):
    question = st.text_area("Question", height=80, placeholder="Ask about your documents…")
    scope = st.selectbox("Search in", list(scope_options), disabled=not documents)
    submitted = st.form_submit_button("Ask", type="primary", disabled=not documents)

if submitted:
    if not question.strip():
        st.warning("Type a question first.")
    else:
        with st.spinner("Searching the documents…"):
            try:
                st.session_state.result = ask(question.strip(), scope_options[scope])
            except Exception as exc:
                st.session_state.result = None
                st.error(f"Something went wrong: {exc}")

result = st.session_state.get("result")
if result:
    st.subheader("Answer")
    if result["answered"]:
        st.markdown(result["answer"])
    else:
        st.warning(result["answer"])
        if result.get("abstain_reason"):
            st.caption(result["abstain_reason"])
    st.caption(f"{result['latency_ms']:.0f} ms · generator: {result['generator']}")

    if result["citations"]:
        st.subheader("Citations")
        for c in result["citations"]:
            label = f"[{c['number']}] {c['filename']} · page {c['page_number']}"
            if c.get("section_title"):
                label += f" · {c['section_title']}"
            with st.expander(label):
                st.markdown(f"> {c['text']}")
                st.markdown(f"[Open page {c['page_number']}]({pdf_link(c['document_id'], c['page_number'])})")

    if result["documents"]:
        st.subheader("Documents")
        for d in result["documents"]:
            pages = ", ".join(
                f"[{p}]({pdf_link(d['document_id'], p)})" for p in d["pages"]
            )
            cites = ", ".join(f"[{n}]" for n in d["citation_numbers"])
            st.markdown(f"📄 **{d['filename']}** — pages {pages} — cited as {cites}")
