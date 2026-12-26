# Research Paper Copilot (v2)

A local, citation-grounded Multi-Document Research Paper Copilot built with **FastAPI**, **Streamlit**, **ChromaDB**, **BM25 + RRF hybrid retrieval**, and **Ollama (`llama3.2`)**. PDFs are parsed with `pymupdf4llm`, deduplicated with a SHA-256 manifest, retrieved using dense `BAAI/bge-base-en-v1.5` embeddings fused with BM25, and verified against inline `[source, p. X]` citations.

## Architecture

```text
Streamlit UI (app.py, :8501)
   │  HTTP (folder upload -> /upload, Q&A -> /ask)
   ▼
FastAPI Backend (api.py, :8000)
   ├── src/ingest.py     -> PyMuPDF4LLM parsing, SHA-256 manifest, ChromaDB upsert
   ├── src/retriever.py  -> Dense BGE + sparse BM25 (RRF) + cache invalidation
   └── src/generator.py  -> Ollama llama3.2 + regex allow-list citation check