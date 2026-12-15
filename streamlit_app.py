"""Streamlit frontend for document upload and chat."""

import os

import requests
import streamlit as st


API_URL = os.getenv("RAG_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Hybrid RAG", page_icon="📚", layout="wide")
st.title("Hybrid RAG")

with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded and st.button("Ingest document"):
        with st.spinner("Extracting, chunking, embedding, and indexing..."):
            response = requests.post(
                f"{API_URL}/api/v1/documents",
                files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                timeout=600,
            )
        if response.ok:
            st.success(f"Indexed {response.json()['chunk_count']} chunks")
        else:
            st.error(response.text)

    st.header("Kaggle Dataset")
    kaggle_file = st.text_input(
        "Dataset file path",
        value=os.getenv("KAGGLE_DATASET_FILE", ""),
        help="Example: a CSV, Parquet, or Markdown file exposed by the Kaggle dataset.",
    )
    if st.button("Ingest Kaggle dataset"):
        if not kaggle_file.strip():
            st.error("Enter the Kaggle dataset file path")
        else:
            with st.spinner("Loading Kaggle DataFrame, chunking, embedding, and indexing..."):
                response = requests.post(
                    f"{API_URL}/api/v1/datasets/kaggle",
                    json={"file_path": kaggle_file.strip()},
                    timeout=600,
                )
            if response.ok:
                data = response.json()
                st.success(
                    f"Kaggle status: {data['status']}; "
                    f"{data.get('chunk_count', 0)} chunks"
                )
            else:
                st.error(response.text)

    try:
        response = requests.get(f"{API_URL}/api/v1/documents", timeout=10)
        if response.ok:
            documents = response.json().get("documents", [])
            for document in documents:
                st.write(f"{document['filename']} — {document['status']}")
    except requests.RequestException:
        st.warning("API is unavailable")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("citations"):
            for citation in message["citations"]:
                st.caption(
                    f"{citation['citation_id']} • page {citation['page_number']}"
                    f" • chunk {citation['chunk_id']}"
                )

question = st.chat_input("Ask a question")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            response = requests.post(
                f"{API_URL}/api/v1/chat",
                json={"question": question},
                timeout=120,
            )
            if response.ok:
                data = response.json()
                st.markdown(data["answer"])
                citations = data.get("citations", [])
                for citation in citations:
                    st.caption(
                        f"{citation['citation_id']} • page {citation['page_number']}"
                        f" • chunk {citation['chunk_id']}"
                    )
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": data["answer"],
                    "citations": citations,
                })
            else:
                st.error(response.text)
        except requests.RequestException as exc:
            st.error(f"Could not reach the RAG API: {exc}")
