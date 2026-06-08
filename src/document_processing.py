from __future__ import annotations

import os
import re
from typing import Iterable, List

try:
    from langchain_community.document_loaders import (
        PDFMinerLoader,
        PyPDFLoader,
        WebBaseLoader,
    )
except ImportError:
    from langchain.document_loaders import PDFMinerLoader, PyPDFLoader, WebBaseLoader

from langchain_core.documents import Document
from bs4 import SoupStrainer


def normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_into_sentences(text: str) -> List[str]:
    if not text.strip():
        return []
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def has_meaningful_text(doc: Document, min_chars: int = 40) -> bool:
    return len(normalize_text(doc.page_content)) >= min_chars


def chunk_sentences(sentences: List[str], max_chars: int = 900, overlap_sentences: int = 2) -> List[str]:
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for sentence in sentences:
        sentence_len = len(sentence)
        if current and current_len + sentence_len + 1 > max_chars:
            chunks.append(" ".join(current))
            overlap = current[-overlap_sentences:] if overlap_sentences > 0 else []
            current = overlap + [sentence]
            current_len = sum(len(s) for s in current) + max(0, len(current) - 1)
        else:
            current.append(sentence)
            current_len += sentence_len + (1 if current_len > 0 else 0)

    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_documents(documents: List[Document], max_chars: int = 900) -> List[Document]:
    chunked_docs: List[Document] = []
    for doc in documents:
        clean = normalize_text(doc.page_content)
        sentences = split_into_sentences(clean)
        if not sentences:
            continue

        for idx, chunk in enumerate(chunk_sentences(sentences, max_chars=max_chars)):
            metadata = dict(doc.metadata)
            metadata["chunk_id"] = idx
            metadata["sentence_count"] = len(split_into_sentences(chunk))
            chunked_docs.append(Document(page_content=chunk, metadata=metadata))

    return chunked_docs


def load_pdf_documents(file_paths: Iterable[str], pdf_loader: str = "pypdf") -> List[Document]:
    docs: List[Document] = []
    for path in file_paths:
        if pdf_loader == "pdfminer":
            loader = PDFMinerLoader(path)
            loaded = loader.load()
            for d in loaded:
                d.metadata["loader"] = "PDFMinerLoader"
        else:
            loader = PyPDFLoader(path)
            loaded = loader.load()
            for d in loaded:
                d.metadata["loader"] = "PyPDFLoader"

        docs.extend(loaded)

    return chunk_documents(docs)


def load_url_documents(urls: Iterable[str]) -> List[Document]:
    docs: List[Document] = []
    os.environ.setdefault(
        "USER_AGENT",
        "InfoGenieBot/1.0 (+https://localhost; retrieval app)",
    )
    for url in urls:
        page_docs: List[Document] = []
        try:
            focused_loader = WebBaseLoader(
                web_paths=[url],
                bs_kwargs={
                    "parse_only": SoupStrainer(
                        ["article", "main", "section", "p", "li", "h1", "h2", "h3"]
                    )
                },
                requests_kwargs={"timeout": 20},
            )
            page_docs = focused_loader.load()
        except Exception:
            page_docs = []

        # Some pages do not expose semantic tags cleanly; fall back to broader parse.
        if not page_docs or not any(has_meaningful_text(d) for d in page_docs):
            try:
                fallback_loader = WebBaseLoader(
                    web_paths=[url],
                    requests_kwargs={"timeout": 20},
                )
                page_docs = fallback_loader.load()
            except Exception:
                page_docs = []

        for d in page_docs:
            d.metadata["source"] = url
            d.metadata["loader"] = "WebBaseLoader"
        docs.extend(page_docs)

    return chunk_documents(docs, max_chars=700)
