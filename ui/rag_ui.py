"""Hybrid RAG UI (Phase 5, Step 17): ask, answer with citations, manage documents.

Run the API first, then:
    uv run streamlit run ui/rag_ui.py

Set HYBRID_RAG_API_URL if the API isn't on http://127.0.0.1:8000.
The UI only talks to the API and never sees provider keys.
"""

import html
import json
import os
import re
from pathlib import Path

import httpx
import streamlit as st

from ui_profile import load_profile

API_URL = os.environ.get("HYBRID_RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")
# Link the browser uses to open PDFs; can differ from API_URL behind Docker.
PUBLIC_API_URL = os.environ.get("HYBRID_RAG_PUBLIC_API_URL", API_URL).rstrip("/")
# Optional corpus profile: display names for files and example questions.
PROFILE = load_profile(os.environ.get("HYBRID_RAG_UI_PROFILE"))

st.set_page_config(page_title="Hybrid RAG · Team Scarlet", page_icon="📄", layout="wide")

STYLES = """
<style>
  #MainMenu, footer {visibility: hidden;}
  [data-testid="stHeader"] {background: transparent; pointer-events: none;}
  [data-testid="stHeader"] button {pointer-events: auto;}
  /* Hide the toolbar's menu items but keep it: it holds the button that reopens the sidebar. */
  [data-testid="stToolbarActions"], [data-testid="stMainMenu"],
  [data-testid="stAppDeployButton"] {display: none;}
  /* Sidebar toggle: always visible, not only on hover. */
  [data-testid="stExpandSidebarButton"],
  [data-testid="stSidebarCollapseButton"] button {background: #fff; border: 1px solid #E5E7EB;
                                                  border-radius: 8px; color: #9E1B32;}
  [data-testid="stSidebarCollapseButton"],
  [data-testid="stSidebarCollapseButton"] * {visibility: visible !important;}
  .block-container {padding-top: 0; padding-bottom: 3rem; max-width: 1240px;}

  .hr-topbar {position: relative; display: flex; flex-wrap: wrap; align-items: center; gap: 0.4rem 0.75rem;
              padding: 0.9rem 0 0.75rem; margin-bottom: 1.1rem; border-bottom: 1px solid #E5E7EB;}
  .hr-topbar::before {content: ""; position: fixed; top: 0; left: 0; right: 0; height: 3px;
                      background: #9E1B32; z-index: 1000;}
  .hr-mark {width: 0.7rem; height: 0.7rem; border-radius: 3px; background: #9E1B32;}
  .hr-team {font-weight: 700; font-size: 0.95rem; letter-spacing: 0.01em; color: #1F2430;}
  .hr-sep {width: 1px; height: 1rem; background: #D1D5DB;}
  .hr-team, .hr-members, .hr-project, .hr-status {white-space: nowrap;}
  .hr-members {font-size: 0.85rem; color: #6B7280;}
  .hr-project {font-size: 0.95rem; color: #6B7280;}
  .hr-topbar .hr-status {margin-left: auto;}

  .hr-header {margin-bottom: 1rem;}
  .hr-title {font-size: 1.5rem; line-height: 1.2; font-weight: 700; letter-spacing: -0.02em; margin: 0;}
  .hr-sub {color: #6B7280; font-size: 0.9rem; margin-top: 0.2rem;}
  .hr-status {display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.8rem;
              color: #374151; background: #fff; border: 1px solid #E5E7EB;
              border-radius: 999px; padding: 0.15rem 0.65rem; margin-left: 0.5rem;}
  .hr-dot {width: 7px; height: 7px; border-radius: 50%; background: #16A34A;}
  .hr-dot.off {background: #DC2626;}

  .st-key-ask {background: #fff; border: 1px solid #E5E7EB; border-radius: 14px;
                          padding: 0.85rem 1rem 0.75rem; box-shadow: 0 1px 2px rgba(16,24,40,.04);}
  .st-key-ask textarea {font-size: 1rem;}

  .hr-label {font-size: 0.75rem; font-weight: 600; letter-spacing: 0.06em;
             text-transform: uppercase; color: #6B7280; margin: 1.25rem 0 0.5rem;}

  .hr-answer {background: #fff; border: 1px solid #E5E7EB; border-left: 4px solid #9E1B32;
              border-radius: 12px; padding: 0.9rem 1.15rem; font-size: 1rem; line-height: 1.65;}
  .hr-answer.abstain {border-left-color: #D97706; color: #4B5563;}
  .hr-cite {display: inline-block; min-width: 1.35rem; text-align: center; font-size: 0.72rem;
            font-weight: 600; color: #9E1B32; background: #F8E9EC; border-radius: 6px;
            padding: 0 0.3rem; margin: 0 0.1rem; vertical-align: 0.15em; text-decoration: none !important;}
  .hr-cite:hover {background: #EFCBD3;}
  .hr-meta {color: #9CA3AF; font-size: 0.8rem; margin-top: 0.5rem;}
  .hr-answer-head {display: flex; align-items: baseline; justify-content: space-between;
                   gap: 1rem; flex-wrap: wrap;}
  .hr-metrics {display: flex; flex-wrap: wrap; gap: 0.35rem; text-transform: none;
               letter-spacing: normal; font-weight: 400;}
  .hr-metric {font-size: 0.76rem; color: #6B7280; white-space: nowrap;}
  .hr-metric + .hr-metric::before {content: "·"; margin-right: 0.35rem; color: #D1D5DB;}
  .hr-metric b {color: #374151; font-weight: 600;}

  .st-key-cites {position: sticky; top: 1rem; max-height: calc(100vh - 2rem); overflow-y: auto;
                 padding: 0 0.25rem 0.5rem 0;}
  .st-key-cites .stMarkdown {padding-bottom: 1rem;}
  [data-testid="stHorizontalBlock"]:has(.st-key-cites) {align-items: flex-start;}
  .hr-label-top {margin-top: 0;}
  .hr-empty {color: #9CA3AF; font-size: 0.88rem; border: 1px dashed #D1D5DB; border-radius: 12px;
             padding: 1.2rem; text-align: center;}

  .hr-card {background: #fff; border: 1px solid #E5E7EB; border-radius: 12px;
            padding: 0.7rem 0.9rem; margin-bottom: 0.5rem; scroll-margin-top: 1rem;
            transition: border-color .2s, box-shadow .2s;}
  .hr-card:target {border-color: #9E1B32; box-shadow: 0 0 0 3px #EFCBD3;}
  .hr-card summary {list-style: none; cursor: pointer;}
  .hr-card summary::-webkit-details-marker {display: none;}
  .hr-card-head {display: flex; align-items: center; gap: 0.55rem; font-size: 0.86rem;}
  .hr-num {flex: none; width: 1.45rem; height: 1.45rem; border-radius: 7px; background: #9E1B32;
           color: #fff; font-weight: 600; font-size: 0.75rem; display: flex;
           align-items: center; justify-content: center;}
  .hr-file {font-weight: 600; color: #1F2430; overflow: hidden; text-overflow: ellipsis;
            white-space: nowrap;}
  .hr-loc {color: #6B7280;}
  .hr-sec {font-size: 0.78rem; margin: 0.15rem 0 0 2rem;}
  .hr-open {margin-left: auto; font-size: 0.78rem; color: #9E1B32 !important;
            text-decoration: none !important; white-space: nowrap;}
  .hr-open:hover {text-decoration: underline !important;}
  .hr-quote {color: #4B5563; font-size: 0.84rem; line-height: 1.55; margin: 0.4rem 0 0 2rem;}
  .hr-preview {display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical;
               overflow: hidden;}
  .hr-full {display: none; border-left: 2px solid #E5E7EB; padding-left: 0.7rem;
            max-height: 14rem; overflow-y: auto;}
  details[open] .hr-preview {display: none;}
  details[open] .hr-full {display: block;}

  .hr-scope {color: #9CA3AF; font-size: 0.82rem;}
  .hr-hint {color: #9CA3AF; font-size: 0.8rem; margin: 1.1rem 0 0.5rem;}
  .st-key-examples button {border-radius: 999px; background: #fff; border: 1px solid #E5E7EB;
                           color: #374151; font-size: 0.85rem; min-height: 2.3rem;
                           justify-content: flex-start; text-align: left;}
  .st-key-examples {flex-wrap: wrap;}
  .st-key-examples button p {white-space: normal;}
  .st-key-examples button:hover {border-color: #9E1B32; color: #9E1B32; background: #F8E9EC;}

  [data-testid="stSidebar"] {background: #fff; border-right: 1px solid #E5E7EB;}
  [data-testid="stSidebar"] .hr-label {margin-top: 0.5rem;}
  .st-key-history button {justify-content: flex-start; text-align: left; font-size: 0.85rem;
                          color: #374151; padding: 0.35rem 0.6rem; border-radius: 8px;
                          width: 100%;}
  .st-key-history button:hover {background: #F8E9EC; color: #9E1B32;}
  .st-key-history button p {display: -webkit-box; -webkit-line-clamp: 2;
                            -webkit-box-orient: vertical; overflow: hidden; line-height: 1.4;}
  .hr-side-empty {color: #9CA3AF; font-size: 0.82rem; line-height: 1.5;}
  .hr-warn {background: #FFFBEB; border: 1px solid #FDE68A; color: #92400E; border-radius: 10px;
            padding: 0.45rem 0.8rem; font-size: 0.82rem; margin-top: 0.5rem;}
  .hr-web {font-size: 0.68rem; font-weight: 600; color: #1D4ED8; background: #DBEAFE;
           border-radius: 6px; padding: 0.05rem 0.4rem; flex: none;}
  .hr-side-doc {font-size: 0.82rem; color: #374151; overflow: hidden; text-overflow: ellipsis;
                white-space: nowrap; padding-top: 0.35rem;}
  .st-key-doclist button {font-size: 0.75rem; min-height: 1.8rem; padding: 0 0.5rem;}

  .hr-more > summary {list-style: none; cursor: pointer; font-size: 0.8rem; font-weight: 600;
                      color: #9E1B32; padding: 0.15rem 0 0.4rem;}
  .hr-more > summary::-webkit-details-marker {display: none;}
  .hr-more > summary::before {content: "▸ ";}
  .hr-more[open] > summary {display: none;}
  .hr-doc-name {font-weight: 600; color: #1F2430; overflow: hidden; text-overflow: ellipsis;
                white-space: nowrap; min-width: 0;}
  .hr-docs {display: flex; flex-direction: column; gap: 0.5rem;}
  .hr-docs .hr-more {display: flex; flex-direction: column; gap: 0.5rem;}
  .hr-doc {background: #fff; border: 1px solid #E5E7EB; border-radius: 10px;
           padding: 0.55rem 0.85rem; font-size: 0.85rem; display: flex; flex-direction: column;}
  .hr-doc .hr-doc-name {display: block;}
  .hr-doc a {color: #9E1B32 !important; text-decoration: none !important;}
  .hr-doc .hr-loc {font-size: 0.8rem;}
</style>
"""
st.markdown(STYLES, unsafe_allow_html=True)


@st.cache_data(ttl=30, show_spinner=False)
def load_documents():
    response = httpx.get(f"{API_URL}/api/documents", timeout=10)
    response.raise_for_status()
    return response.json()


def ask(question):
    """Ask across all indexed documents."""
    payload = {"question": question, "session_id": st.session_state.session_id}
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


def citation_link(c):
    if c.get("source_type") == "web":
        return c.get("url") or "#"
    return pdf_link(c["document_id"], c["page_number"])


def api_error_detail(response):
    try:
        return response.json().get("detail") or response.text
    except ValueError:
        return response.text


def upload_pdf(uploaded):
    response = httpx.post(
        f"{API_URL}/api/documents",
        files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
        timeout=600,
    )
    if response.status_code != 200:
        raise RuntimeError(api_error_detail(response))
    return response.json()


def delete_document(document_id):
    response = httpx.delete(f"{API_URL}/api/documents/{document_id}", timeout=60)
    if response.status_code != 200:
        raise RuntimeError(api_error_detail(response))
    return response.json()


TEAM_MEMBERS = "Ranjit · Manisha · Subijoy · Sharon"

# How the evidence was found, beyond the sources themselves (shown as an extra pill).
CRAG_LABELS = {
    "corrected": "found after rewriting the question",
    "ambiguous": "partial match",
}


def source_label(result):
    """Where the answer's cited evidence came from: documents, web, or both."""
    if not result.get("answered"):
        return None
    kinds = {c.get("source_type", "document") for c in result.get("citations") or []}
    if kinds == {"document", "web"}:
        return "documents + web"
    if kinds == {"web"}:
        return "web"
    if kinds == {"document"}:
        return "documents"
    return None


def render_answer(text):
    """Escape the answer and turn [n] markers into links to citation cards."""
    escaped = html.escape(text)

    def link(match):
        numbers = re.findall(r"\d+", match.group(1))
        return "".join(f'<a class="hr-cite" href="#cite-{n}">{n}</a>' for n in numbers)

    # [3] and grouped markers like [1, 2] or [1,2,4]: one clickable chip per number.
    return re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", link, escaped)


VISIBLE_ITEMS = 2


def show_first(items, noun, visible=VISIBLE_ITEMS):
    """Show the first few items; tuck the rest behind a 'Show N more' toggle."""
    shown, hidden = items[:visible], items[visible:]
    if not hidden:
        return "".join(shown)
    label = f"Show {len(hidden)} more {noun}{'s' if len(hidden) > 1 else ''}"
    return (
        "".join(shown)
        + f'<details class="hr-more"><summary>{label}</summary>{"".join(hidden)}</details>'
    )


def render_metrics(result):
    """One slim line: response time, chunks searched, reranked, top relevance."""
    m = result.get("metrics") or {}
    pills = [f"<b>{result['latency_ms'] / 1000:.2f} s</b>"]
    if m.get("chunks_searched") is not None:
        pills.append(f"<b>{m['chunks_searched']:,}</b> chunks searched")
    if m.get("candidates_reranked") is not None:
        pills.append(f"<b>{m['candidates_reranked']}</b> reranked")
    if m.get("top_relevance_score") is not None:
        pills.append(f"top relevance <b>{m['top_relevance_score']:.2f}</b>")
    correction = result.get("correction") or {}
    source = source_label(result)
    if source:
        pills.append(f"<b>{source}</b>")
    label = CRAG_LABELS.get(correction.get("status"))
    if label:
        pills.append(f"<b>{label}</b>")
    if correction.get("web_query") and source not in ("web", "documents + web"):
        pills.append("<b>web searched</b>")
    if result.get("provider"):
        pills.append(f"{html.escape(result['provider'])}")
    return '<div class="hr-metrics">' + "".join(
        f'<span class="hr-metric">{p}</span>' for p in pills
    ) + "</div>"


try:
    documents = load_documents()
    api_error = None
except Exception as exc:  # API down or still indexing
    documents, api_error = [], exc

status = (
    '<span class="hr-status"><span class="hr-dot off"></span>API offline</span>'
    if api_error
    else f'<span class="hr-status"><span class="hr-dot"></span>{len(documents)} documents indexed</span>'
)
st.markdown(
    f'<div class="hr-topbar"><span class="hr-mark"></span>'
    f'<span class="hr-team">Team Scarlet</span><span class="hr-members">{TEAM_MEMBERS}</span>'
    '<span class="hr-sep"></span>'
    f'<span class="hr-project">Hybrid RAG</span>{status}</div>'
    '<div class="hr-header"><div class="hr-title">Ask your documents</div>'
    '<div class="hr-sub">Ask a question and get an answer grounded in your documents, '
    "with the exact passages it comes from.</div></div>",
    unsafe_allow_html=True,
)
if api_error:
    st.error(f"Can't reach the API at {API_URL}. Is it running? ({api_error})")

if PROFILE.error:
    st.warning(PROFILE.error)

# Questions the loaded corpus answers well; shown as chips on the empty page.
EXAMPLES = list(PROFILE.examples)
HISTORY_LIMIT = 10

# Saved to a local file so the list survives page reloads and restarts.
HISTORY_FILE = Path(
    os.environ.get(
        "HYBRID_RAG_UI_HISTORY",
        Path(__file__).resolve().parent.parent / "data" / "ui_recent_questions.json",
    )
)


def load_history():
    try:
        return json.loads(HISTORY_FILE.read_text())[:HISTORY_LIMIT]
    except (OSError, ValueError):
        return []


def save_history(history):
    try:
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        HISTORY_FILE.write_text(json.dumps(history))
    except OSError:
        pass  # Keeping the list in memory is enough if the file can't be written.


if "history" not in st.session_state:
    st.session_state.history = load_history()
if "session_id" not in st.session_state:
    import uuid

    st.session_state.session_id = str(uuid.uuid4())


def pick_example(text):
    st.session_state.question = text
    st.session_state.run_now = True


def open_history(index):
    entry = st.session_state.history[index]
    st.session_state.result = entry
    st.session_state.question = entry["question"]


def remember(result):
    history = [h for h in st.session_state.history if h["question"] != result["question"]]
    st.session_state.history = [result, *history][:HISTORY_LIMIT]
    save_history(st.session_state.history)


left, right = st.columns([3, 2], gap="large")

with left:
    with st.container(key="ask"):
        question = st.text_area(
            "Question",
            height=68,
            placeholder=PROFILE.placeholder,
            label_visibility="collapsed",
            key="question",
        )
        col_hint, col_button = st.columns([3, 1], vertical_alignment="center")
        with col_hint:
            if documents:
                st.markdown(
                    f'<div class="hr-scope">Searches all {len(documents)} documents</div>',
                    unsafe_allow_html=True,
                )
        with col_button:
            submitted = st.button(
                "Ask", type="primary", disabled=not documents, use_container_width=True
            )

    if submitted or st.session_state.pop("run_now", False):
        if not question.strip():
            st.warning("Type a question first.")
        else:
            with st.spinner("Searching the documents…"):
                try:
                    st.session_state.result = ask(question.strip())
                    remember(st.session_state.result)
                except Exception as exc:
                    st.session_state.result = None
                    st.error(f"Something went wrong: {exc}")

    result = st.session_state.get("result")
    if not result and documents:
        st.markdown('<div class="hr-hint">Try one of these</div>', unsafe_allow_html=True)
        with st.container(key="examples", horizontal=True, gap="small"):
            for i, example in enumerate(EXAMPLES):
                st.button(
                    example,
                    key=f"example-{i}",
                    on_click=pick_example,
                    args=(example,),
                )
    if result:
        if result["answered"]:
            body = f'<div class="hr-answer">{render_answer(result["answer"])}</div>'
        else:
            reason = result.get("abstain_reason")
            extra = f'<div class="hr-meta">{html.escape(reason)}</div>' if reason else ""
            body = (
                f'<div class="hr-answer abstain">{html.escape(result["answer"])}{extra}</div>'
            )
        warnings = "".join(
            f'<div class="hr-warn">{html.escape(w)}</div>' for w in result.get("warnings") or []
        )
        st.markdown(
            f'<div class="hr-label hr-answer-head"><span>Answer</span>{render_metrics(result)}</div>'
            f"{body}{warnings}",
            unsafe_allow_html=True,
        )


# Citations sit beside the answer in a panel that stays in view while scrolling.
with right, st.container(key="cites"):
    citations = result["citations"] if result else []
    if citations:
        cards = []
        for c in citations:
            is_web = c.get("source_type") == "web"
            if is_web:
                loc = html.escape(c.get("url") or "")
            else:
                loc = f"p. {c['page_number']}"
                if c.get("section_title"):
                    loc += f" · {html.escape(c['section_title'])}"
            badge = '<span class="hr-web">WEB</span>' if is_web else ""
            quote = html.escape(" ".join(c["text"].split()))
            link = html.escape(citation_link(c), quote=True)
            cards.append(
                f'<details class="hr-card" id="cite-{c["number"]}"><summary>'
                f'<div class="hr-card-head"><span class="hr-num">{c["number"]}</span>'
                f'<span class="hr-file" title="{html.escape(c["filename"], quote=True)}">'
                f'{html.escape(c["filename"] if is_web else PROFILE.label(c["filename"]))}</span>{badge}'
                f'<a class="hr-open" href="{link}" target="_blank" rel="noopener noreferrer">Open ↗</a></div>'
                f'<div class="hr-loc hr-sec">{loc}</div>'
                f'<div class="hr-quote hr-preview">{quote}</div></summary>'
                f'<div class="hr-quote hr-full">{quote}</div></details>'
            )
        st.markdown(
            f'<div class="hr-label hr-label-top">Citations · {len(citations)}</div>'
            f'{show_first(cards, "citation")}',
            unsafe_allow_html=True,
        )
    else:
        msg = (
            "This answer has no citations."
            if result
            else "Citations for the answer will show up here, with the page each one comes from."
        )
        st.markdown(
            f'<div class="hr-label hr-label-top">Citations</div>'
            f'<div class="hr-empty">{msg}</div>',
            unsafe_allow_html=True,
        )

    if result and result.get("web_sources"):
        web_chips = [
            f'<div class="hr-doc"><span class="hr-doc-name"><span class="hr-web">WEB</span> '
            f'{html.escape(w["title"])}</span><span class="hr-loc">'
            f'<a href="{html.escape(w["url"], quote=True)}" target="_blank" rel="noopener noreferrer">'
            f'{html.escape(w["url"])}</a> · cited {" ".join(f"[{n}]" for n in w["citation_numbers"])}'
            "</span></div>"
            for w in result["web_sources"]
        ]
        st.markdown(
            f'<div class="hr-label">Web sources · {len(web_chips)}</div>'
            f'<div class="hr-docs">{show_first(web_chips, "web source")}</div>',
            unsafe_allow_html=True,
        )

    if result and result["documents"]:
        chips = []
        for d in result["documents"]:
            pages = ", ".join(
                f'<a href="{pdf_link(d["document_id"], p)}" target="_blank">{p}</a>'
                for p in d["pages"]
            )
            cites = " ".join(f"[{n}]" for n in d["citation_numbers"])
            label = "p." if len(d["pages"]) == 1 else "pp."
            chips.append(
                f'<div class="hr-doc"><span class="hr-doc-name" title="{html.escape(d["filename"], quote=True)}">'
                f'📄 {html.escape(PROFILE.label(d["filename"]))}</span>'
                f'<span class="hr-loc">{label} {pages} · cited {cites}</span></div>'
            )
        st.markdown(
            f'<div class="hr-label">Documents · {len(chips)}</div>'
            f'<div class="hr-docs">{show_first(chips, "document")}</div>',
            unsafe_allow_html=True,
        )

# Rendered last so a question asked in this run is already in the list.
with st.sidebar:
    st.markdown('<div class="hr-label">Documents</div>', unsafe_allow_html=True)
    if not api_error:
        uploaded = st.file_uploader("Add a PDF", type=["pdf"], label_visibility="collapsed")
        if uploaded is not None and st.button("Upload and index", type="primary", use_container_width=True):
            with st.spinner(f"Indexing {uploaded.name}…"):
                try:
                    info = upload_pdf(uploaded)
                    load_documents.clear()
                    if info["status"] == "DUPLICATE":
                        st.info(f"{info['filename']} is already indexed.")
                    else:
                        st.success(f"Indexed {info['filename']}: {info['chunk_count']} chunks.")
                except Exception as exc:
                    st.error(f"Upload failed: {exc}")
        with st.container(key="doclist"):
            try:
                current_docs = load_documents()
            except Exception:
                current_docs = []
            for doc in sorted(current_docs, key=lambda d: PROFILE.label(d["filename"]).lower()):
                name_col, del_col = st.columns([4, 1], vertical_alignment="center")
                with name_col:
                    st.markdown(
                        f'<div class="hr-side-doc" title="{html.escape(doc["filename"], quote=True)}">'
                        f'📄 {html.escape(PROFILE.label(doc["filename"]))}</div>',
                        unsafe_allow_html=True,
                    )
                with del_col:
                    if st.button("✕", key=f"del-{doc['document_id']}", help=f"Delete {PROFILE.label(doc['filename'])}"):
                        try:
                            delete_document(doc["document_id"])
                            load_documents.clear()
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Delete failed: {exc}")
    st.markdown('<div class="hr-label">Recent questions</div>', unsafe_allow_html=True)
    if st.session_state.history:
        with st.container(key="history"):
            for i, entry in enumerate(st.session_state.history):
                st.button(
                    entry["question"],
                    key=f"history-{i}",
                    type="tertiary",
                    on_click=open_history,
                    args=(i,),
                )
    else:
        st.markdown(
            '<div class="hr-side-empty">Questions you ask will show up here, '
            "so you can jump back to an earlier answer.</div>",
            unsafe_allow_html=True,
        )
