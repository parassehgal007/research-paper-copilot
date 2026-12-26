from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src import retriever
from src.generator import generate_grounded_response
from src.ingest import ingest_pdfs
from src.retriever import query_based_retrieval

app = FastAPI(title="Research Paper Copilot API", version="2.0.0")

DATA_DIR = Path("./data")


class IngestRequest(BaseModel):
    data_dir: str = Field(default="./data", description="Directory containing PDFs")
    reindex: bool = Field(default=False, description="Force re-ingestion of all PDFs")


class IngestResponse(BaseModel):
    status: str = "completed"
    saved_files: list[str] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    cache_cleared: bool = False


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)
    model: str = Field(default="llama3.2")
    source_filter: str | None = None


class CitationSource(BaseModel):
    id: str | None = None
    source: str | None = None
    page: int | str | None = None
    rrf_score: float | None = None
    distance: float | None = None


class AskResponse(BaseModel):
    answer: str
    citations: list[str]
    unverified_citations: list[str]
    sources: list[CitationSource]


def _clear_bm25_cache() -> bool:
    for fn_name in ("clear_bm25_cache", "invalidate_bm25_cache", "reset_bm25_cache"):
        fn = getattr(retriever, fn_name, None)
        if callable(fn):
            fn()
            return True
    cache = getattr(retriever, "_BM25_CACHE", None)
    if isinstance(cache, dict):
        cache.clear()
        return True
    return False


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict[str, Any]:
    target = Path(req.data_dir)
    if not target.exists():
        raise HTTPException(status_code=400, detail=f"Directory not found: {req.data_dir}")
    summary = ingest_pdfs(data_dir=str(target), reindex=req.reindex)
    cache_cleared = _clear_bm25_cache()
    return {"summary": summary, "cache_cleared": cache_cleared}


@app.post("/upload", response_model=IngestResponse)
async def upload(
    files: list[UploadFile] = File(...),
    reindex: bool = False,
) -> IngestResponse:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    saved_files: list[str] = []

    for upload in files:
        safe_name = Path(upload.filename or "").name
        if not safe_name.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Only PDF files are supported (got '{upload.filename}').",
            )

        content = await upload.read()
        if not content.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid PDF header in '{safe_name}'.",
            )

        (DATA_DIR / safe_name).write_bytes(content)
        saved_files.append(safe_name)

    summary = ingest_pdfs(data_dir=str(DATA_DIR), reindex=reindex)
    cache_cleared = _clear_bm25_cache()

    return IngestResponse(
        status="completed",
        saved_files=saved_files,
        summary=summary if isinstance(summary, dict) else {"result": summary},
        cache_cleared=cache_cleared,
    )


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    hits = query_based_retrieval(query=req.query, top_k=req.top_k)

    if req.source_filter:
        target_source = req.source_filter.strip().lower()
        hits = [h for h in hits if (h.get("source") or "").lower() == target_source]

    if not hits:
        return AskResponse(
            answer="I don't know the answer based on the provided papers",
            citations=[],
            unverified_citations=[],
            sources=[],
        )

    grounded = generate_grounded_response(hits=hits, query=req.query, model=req.model)
    sources = [
        CitationSource(
            id=h.get("id"),
            source=h.get("source"),
            page=h.get("page"),
            rrf_score=h.get("rrf_score"),
            distance=h.get("distance"),
        )
        for h in hits
    ]

    return AskResponse(
        answer=grounded["answer"],
        citations=grounded["citations"],
        unverified_citations=grounded["unverified_citations"],
        sources=sources,
    )