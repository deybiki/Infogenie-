# InfoGenie - 3 Chatbot RAG Suite

This project provides 3 chatbots in one Streamlit app:

1. PDF RAG Bot: Upload PDF files and ask questions from their content.
2. URL RAG Bot: Add one or more URLs and ask questions with source link citations.
3. Custom LLM Bot: Ask free-form questions with audience, tone, and word limit controls.

## Stack

- UI: Streamlit + custom HTML/CSS styling
- RAG: LangChain + Chroma
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- LLM: Llama 2 via Ollama (`llama2`)

## Prerequisites

1. Python 3.10+
2. Ollama installed and running
3. Pull Llama 2 in Ollama:

```bash
ollama pull llama2
```

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

## Notes

- Chroma semantic indexes are persisted in:
  - `data/pdf_chroma`
  - `data/url_chroma`
- PDF ingestion supports both `PyPDFLoader` and `PDFMinerLoader` (switch in sidebar).
- Document processing pipeline includes PDF parsing, sentence splitting, text chunking, and embedding creation.
- URL bot answers include the source URLs used for retrieval.
- If your PDFs are scanned (image-only), add OCR before ingestion.
