from __future__ import annotations

import shutil
from pathlib import Path
from typing import List

try:
    from langchain_community.llms import Ollama
except ImportError:
    from langchain.llms import Ollama

from langchain_core.documents import Document

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain.embeddings import HuggingFaceEmbeddings

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM = "llama2"


def get_embeddings() -> HuggingFaceEmbeddings:
    # Embedding creation layer using MiniLM-L6-v2
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def get_llm(model_name: str = DEFAULT_LLM, temperature: float = 0.2) -> Ollama:
    return Ollama(model=model_name, temperature=temperature)


def build_or_update_chroma(
    documents: List[Document],
    persist_directory: str,
    collection_name: str,
    embeddings: HuggingFaceEmbeddings,
    reset_collection: bool = False,
) -> Chroma:
    if not documents:
        raise ValueError(
            "No documents/chunks available for indexing. "
            "The source content may be empty, blocked, or not extractable."
        )

    if reset_collection:
        persist_path = Path(persist_directory)
        if persist_path.exists():
            shutil.rmtree(persist_path, ignore_errors=True)

    db = Chroma(
        collection_name=collection_name,
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )
    db.add_documents(documents)
    return db


def load_chroma(
    persist_directory: str,
    collection_name: str,
    embeddings: HuggingFaceEmbeddings,
) -> Chroma:
    return Chroma(
        collection_name=collection_name,
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )
