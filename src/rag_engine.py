from __future__ import annotations

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

from src.retrieval_storage import DEFAULT_LLM, get_llm


def pdf_qa_chain(db: Chroma, model_name: str = DEFAULT_LLM) -> RetrievalQA:
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "You are a precise assistant that answers from PDF context only. "
            "If the answer is not present, say you cannot find it in the uploaded PDFs.\n\n"
            "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
        ),
    )
    llm = get_llm(model_name=model_name, temperature=0.2)
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=db.as_retriever(search_kwargs={"k": 4}),
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )


def url_qa_chain(db: Chroma, model_name: str = DEFAULT_LLM) -> RetrievalQA:
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "You are a web-grounded assistant. Answer using only the retrieved URL context. "
            "If missing, say it is not available in the provided URLs. "
            "Keep the answer factual and concise.\n\n"
            "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
        ),
    )
    llm = get_llm(model_name=model_name, temperature=0.2)
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=db.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 8, "fetch_k": 30, "lambda_mult": 0.5},
        ),
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )


def generate_custom_response(
    question: str,
    audience: str,
    tone: str,
    word_limit: int,
    model_name: str = DEFAULT_LLM,
) -> str:
    llm = get_llm(model_name=model_name, temperature=0.4)
    instruction = (
        "You are a helpful writing assistant. "
        f"Target audience: {audience}. "
        f"Tone: {tone}. "
        f"Maximum words: {word_limit}. "
        "Be clear, direct, and accurate."
    )
    prompt = f"{instruction}\n\nQuestion: {question}\n\nAnswer:"
    return llm.invoke(prompt).strip()
