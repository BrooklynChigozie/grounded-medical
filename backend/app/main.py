"""FastAPI entry point for ingestion, retrieval and explanation."""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import psycopg2
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi import Path as PathParam
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints

from app.embeddings.embedder import ModelUnavailable
from app.generation.explainer import (
    MAX_REPORT_CHARS,
    Explanation,
    ExplanationError,
    explain_report,
)
from app.generation.routes import router as explanation_router
from app.ingestion.pdf_parser import InvalidPDF, PDFTooLarge
from app.pipeline import OCRUnavailable, ingest_document
from app.retrieval.hybrid_retriever import EmbeddingModelMismatch, hybrid_retrieve
from app.retrieval.reranker import rerank
from app.retrieval.vector_store import DocumentNotFound, SearchChunk, get_document

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_DOCUMENT_ID = 2**63 - 1
logger = logging.getLogger(__name__)

app = FastAPI(title="Grounded Medical Copilot")
app.include_router(explanation_router)


@app.exception_handler(DocumentNotFound)
async def missing_document(_request: Request, _exc: DocumentNotFound) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": "Document not found."})


@app.exception_handler(psycopg2.Error)
async def database_error(_request: Request, exc: psycopg2.Error) -> JSONResponse:
    logger.error("Document database operation failed (%s).", type(exc).__name__)
    return JSONResponse(
        status_code=503, content={"detail": "The document database is unavailable."}
    )


@app.exception_handler(ModelUnavailable)
@app.exception_handler(OCRUnavailable)
async def processing_error(
    _request: Request, exc: ModelUnavailable | OCRUnavailable
) -> JSONResponse:
    logger.warning("%s (%s).", type(exc).__name__, type(exc.__cause__).__name__)
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.post("/upload")
def upload_document(file: Annotated[UploadFile, File()]):
    filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    if not filename.lower().endswith(".pdf") or "\x00" in filename:
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported.")

    data = file.file.read(MAX_PDF_BYTES + 1)
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(
            status_code=413, detail="PDF uploads are limited to 10 MiB."
        )

    try:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.pdf"
            path.write_bytes(data)
            document_id = ingest_document(str(path), filename)
    except PDFTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from None
    except InvalidPDF as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None

    return {"document_id": document_id, "filename": filename}


class SearchRequest(BaseModel):
    document_id: Annotated[int, Field(strict=True, gt=0, le=MAX_DOCUMENT_ID)]
    query: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1_000)
    ]


class SearchResponse(BaseModel):
    query: str
    results: list[SearchChunk]


@app.post("/search", response_model=SearchResponse)
def search_document(request: SearchRequest) -> SearchResponse:
    try:
        candidates = hybrid_retrieve(request.document_id, request.query)
    except EmbeddingModelMismatch:
        raise HTTPException(
            status_code=409,
            detail="Re-upload this document to use the current embedding model.",
        ) from None

    return SearchResponse(
        query=request.query, results=rerank(request.query, candidates)
    )


@app.post("/documents/{document_id}/explain", response_model=Explanation)
async def explain_document(
    document_id: Annotated[int, PathParam(gt=0, le=MAX_DOCUMENT_ID)],
) -> Explanation:
    document = await run_in_threadpool(get_document, document_id)
    report_text = document.full_text.strip()
    if len(report_text) > MAX_REPORT_CHARS:
        raise HTTPException(
            status_code=413, detail="The report exceeds the explanation text limit."
        )
    try:
        return await explain_report(report_text)
    except ExplanationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None


@app.get("/health")
async def health():
    return {"status": "ok"}
