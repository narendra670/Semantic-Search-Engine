import shutil
import tempfile
from pathlib import Path
from typing import Dict, Optional

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

router = APIRouter()

ALLOWED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural language search query")
    top_k: int = Field(default=10, ge=1, le=100, description="Number of results to return")
    metadata_filter: Optional[Dict] = Field(
        default=None,
        description="ChromaDB where filter, e.g. {'file_type': 'pdf'}",
    )
    min_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score (0-1) for results",
    )


class IngestRequest(BaseModel):
    path: str = Field(..., description="File or directory path to index")


@router.get("/health")
async def health(request: Request):
    engine = request.app.state.engine
    return {"status": "ok", "indexed_chunks": engine.stats()["indexed_chunks"]}


@router.post("/ingest/path")
async def ingest_path(request: Request, body: IngestRequest):
    engine = request.app.state.engine
    path = Path(body.path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Path not found: {body.path}")
    try:
        count = engine.ingest(str(path))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"indexed_chunks": count, "path": str(path)}


@router.post("/ingest/upload")
async def ingest_upload(request: Request, file: UploadFile = File(...)):
    engine = request.app.state.engine
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{extension}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )
    suffix = extension or ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        count = engine.ingest(tmp_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    return {"indexed_chunks": count, "filename": file.filename}


@router.post("/search")
async def search(request: Request, body: SearchRequest):
    engine = request.app.state.engine
    results = engine.search(
        query=body.query,
        top_k=body.top_k,
        where=body.metadata_filter,
        min_score=body.min_score,
    )
    return {"query": body.query, "count": len(results), "results": results}


@router.get("/documents")
async def list_documents(request: Request):
    engine = request.app.state.engine
    documents = engine.documents()
    return {"count": len(documents), "documents": documents}


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str, request: Request):
    engine = request.app.state.engine
    engine.delete_document(doc_id)
    return {"deleted": doc_id}


@router.get("/stats")
async def stats(request: Request):
    engine = request.app.state.engine
    return engine.stats()
