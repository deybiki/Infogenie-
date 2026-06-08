import os
import shutil
from pathlib import Path
from typing import List, Set

import streamlit as st

from src.document_processing import load_pdf_documents, load_url_documents
from src.rag_engine import generate_custom_response, pdf_qa_chain, url_qa_chain
from src.retrieval_storage import (
    get_embeddings,
    build_or_update_chroma,
    load_chroma,
)


st.set_page_config(page_title="InfoGenie Chatbot Suite", layout="wide")

PDF_DB_PATH = "data/pdf_chroma"
URL_DB_PATH = "data/url_chroma"
PDF_COLLECTION = "pdf_semantic_index"
URL_COLLECTION = "url_semantic_index"
LLM_MODEL = "llama2"
UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

    :root {
      --bg: #f2efe7;
      --surface: #ffffff;
      --ink: #1f2937;
      --accent: #0f766e;
      --accent-soft: #ccfbf1;
      --border: #d1d5db;
    }

    .stApp {
      background: radial-gradient(circle at top right, #d1fae5 0%, var(--bg) 45%, #e5e7eb 100%);
      color: var(--ink);
      font-family: 'IBM Plex Sans', sans-serif;
    }

    h1, h2, h3 {
      font-family: 'Space Grotesk', sans-serif;
      letter-spacing: -0.02em;
    }

    .suite-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1rem 1.1rem;
      box-shadow: 0 8px 24px rgba(0,0,0,0.05);
      margin-bottom: 1rem;
      animation: fadeIn 0.45s ease-out;
    }

    @keyframes fadeIn {
      from {opacity: 0; transform: translateY(8px);} to {opacity: 1; transform: translateY(0);} 
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.title("InfoGenie: 3-Chatbot RAG Suite")
st.caption("PDF RAG, URL RAG with citations, and a custom LLM response bot")


if "pdf_history" not in st.session_state:
    st.session_state.pdf_history = []
if "url_history" not in st.session_state:
    st.session_state.url_history = []
if "custom_history" not in st.session_state:
    st.session_state.custom_history = []


embeddings = get_embeddings()


def unique_sources(source_documents) -> List[str]:
    seen: Set[str] = set()
    ordered = []
    for doc in source_documents:
        src = doc.metadata.get("source") or doc.metadata.get("file_path") or "Unknown"
        if src not in seen:
            seen.add(src)
            ordered.append(src)
    return ordered


def save_uploaded_pdfs(files) -> List[str]:
    paths = []
    for f in files:
        file_path = UPLOAD_DIR / f.name
        with open(file_path, "wb") as out:
            out.write(f.getbuffer())
        paths.append(str(file_path))
    return paths


tab_pdf, tab_url, tab_custom = st.tabs(["PDF Chatbot", "URL Chatbot", "Custom Chatbot"])


with tab_pdf:
    st.markdown("<div class='suite-card'>", unsafe_allow_html=True)
    st.subheader("PDF Extraction + Q&A")
    uploaded = st.file_uploader("Upload one or more PDF files", type=["pdf"], accept_multiple_files=True)
    st.caption(f"Fixed model: `{LLM_MODEL}`")
    reset_pdf = st.checkbox("Replace previous PDF index on ingest", value=True, key="reset_pdf")

    if st.button("Ingest PDFs", type="primary"):
        if not uploaded:
            st.warning("Please upload at least one PDF.")
        else:
            try:
                pdf_paths = save_uploaded_pdfs(uploaded)
                loader_name = st.session_state.get("pdf_loader", "PyPDFLoader")
                docs = load_pdf_documents(
                    pdf_paths, pdf_loader="pdfminer" if loader_name == "PDFMinerLoader" else "pypdf"
                )
                if not docs:
                    st.warning("No extractable text found in uploaded PDFs.")
                else:
                    build_or_update_chroma(
                        docs, PDF_DB_PATH, PDF_COLLECTION, embeddings, reset_collection=reset_pdf
                    )
                    st.success(f"Indexed {len(uploaded)} PDF file(s), {len(docs)} chunks.")
            except Exception as e:
                st.error(f"PDF ingest error: {e}")

    pdf_query = st.text_input("Ask a question from uploaded PDFs", key="pdf_query")
    if st.button("Ask PDF Bot"):
        if not pdf_query.strip():
            st.warning("Enter a question first.")
        else:
            try:
                db = load_chroma(PDF_DB_PATH, PDF_COLLECTION, embeddings)
                chain = pdf_qa_chain(db, model_name=LLM_MODEL)
                result = chain.invoke({"query": pdf_query})
                answer = result["result"]
                sources = unique_sources(result.get("source_documents", []))
                st.session_state.pdf_history.append(
                    {"q": pdf_query, "a": answer, "sources": sources}
                )
            except Exception as e:
                st.error(f"PDF bot error: {e}")

    for item in reversed(st.session_state.pdf_history):
        st.markdown(f"**You:** {item['q']}")
        st.markdown(f"**Bot:** {item['a']}")
        if item["sources"]:
            st.markdown("**Sources:**")
            for src in item["sources"]:
                st.markdown(f"- `{src}`")
        st.markdown("---")
    st.markdown("</div>", unsafe_allow_html=True)


with tab_url:
    st.markdown("<div class='suite-card'>", unsafe_allow_html=True)
    st.subheader("URL Extraction + Q&A with Citations")

    default_urls = "https://python.langchain.com/docs/introduction/, https://streamlit.io/"
    raw_urls = st.text_area(
        "Enter one or more URLs (comma-separated)",
        value=default_urls,
        height=120,
    )
    st.caption(f"Fixed model: `{LLM_MODEL}`")
    reset_url = st.checkbox("Replace previous URL index on ingest", value=True, key="reset_url")

    if st.button("Ingest URLs", type="primary"):
        urls = [u.strip() for u in raw_urls.split(",") if u.strip()]
        if not urls:
            st.warning("Add at least one URL.")
        else:
            try:
                docs = load_url_documents(urls)
                if not docs:
                    st.warning(
                        "Could not extract usable text from these URLs. "
                        "Try a different page or a page that has static visible content."
                    )
                else:
                    build_or_update_chroma(
                        docs, URL_DB_PATH, URL_COLLECTION, embeddings, reset_collection=reset_url
                    )
                    st.success(f"Indexed {len(urls)} URL(s), {len(docs)} chunks.")
            except Exception as e:
                st.error(f"URL ingest error: {e}")

    url_query = st.text_input("Ask a question from URLs", key="url_query")
    if st.button("Ask URL Bot"):
        if not url_query.strip():
            st.warning("Enter a question first.")
        else:
            try:
                db = load_chroma(URL_DB_PATH, URL_COLLECTION, embeddings)
                chain = url_qa_chain(db, model_name=LLM_MODEL)
                result = chain.invoke({"query": url_query})
                answer = result["result"]
                sources = unique_sources(result.get("source_documents", []))
                st.session_state.url_history.append(
                    {"q": url_query, "a": answer, "sources": sources}
                )
            except Exception as e:
                st.error(f"URL bot error: {e}")

    for item in reversed(st.session_state.url_history):
        st.markdown(f"**You:** {item['q']}")
        st.markdown(f"**Bot:** {item['a']}")
        if item["sources"]:
            st.markdown("**Source URLs:**")
            for src in item["sources"]:
                st.markdown(f"- {src}")
        st.markdown("---")
    st.markdown("</div>", unsafe_allow_html=True)


with tab_custom:
    st.markdown("<div class='suite-card'>", unsafe_allow_html=True)
    st.subheader("Custom Use-Case Chatbot")

    question = st.text_area("Your question", height=120)
    col1, col2, col3 = st.columns(3)
    with col1:
        audience = st.selectbox(
            "Target audience",
            ["General", "Student", "Researcher", "Business", "Developer"],
            index=0,
        )
    with col2:
        tone = st.selectbox("Tone", ["Simple", "Academic", "Professional", "Friendly"], index=0)
    with col3:
        word_limit = st.slider("Word limit", min_value=50, max_value=500, value=150, step=10)

    st.caption(f"Fixed model: `{LLM_MODEL}`")

    if st.button("Generate Response", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                response = generate_custom_response(
                    question=question,
                    audience=audience,
                    tone=tone,
                    word_limit=word_limit,
                    model_name=LLM_MODEL,
                )
                st.session_state.custom_history.append(
                    {
                        "q": question,
                        "a": response,
                        "audience": audience,
                        "tone": tone,
                        "limit": word_limit,
                    }
                )
            except Exception as e:
                st.error(f"Custom bot error: {e}")

    for item in reversed(st.session_state.custom_history):
        st.markdown(f"**You:** {item['q']}")
        st.markdown(
            f"**Settings:** audience={item['audience']} | tone={item['tone']} | word_limit={item['limit']}"
        )
        st.markdown(f"**Bot:** {item['a']}")
        st.markdown("---")
    st.markdown("</div>", unsafe_allow_html=True)


with st.sidebar:
    st.header("System")
    st.markdown("- Embedding: `all-MiniLM-L6-v2`")
    st.markdown("- LLM backend: Ollama")
    st.markdown(f"- Fixed model: `{LLM_MODEL}`")
    st.markdown("- Vector store: `Chroma`")
    st.selectbox("PDF Loader", ["PyPDFLoader", "PDFMinerLoader"], key="pdf_loader")

    if st.button("Clear Chat Histories"):
        st.session_state.pdf_history = []
        st.session_state.url_history = []
        st.session_state.custom_history = []
        st.success("Cleared all chat history.")

    if st.button("Delete Local Vector Indexes"):
        for path in [PDF_DB_PATH, URL_DB_PATH]:
            if os.path.exists(path):
                shutil.rmtree(path, ignore_errors=True)
        st.success("Removed local Chroma indexes.")
