"""
API entry point for the ingestion + retrieval side of the pipeline.
 
Endpoints here:
  POST /upload  — upload a PDF, runs the full ingestion pipeline
  POST /search  — hybrid retrieval + reranking for a query against a document
 
T's part (LLM generation, citation validator, chat) calls /search
internally (or imports hybrid_retrieve + rerank directly) to get the
grounded chunks it needs before generating an answer.
"""
import shutil
import tempfile
import os
 
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
 
from app.pipeline import ingest_document
from app.retrieval.hybrid_retriever import hybrid_retrieve
from app.retrieval.reranker import rerank
 
app = FastAPI(title="Grounded Medical Copilot — Ingestion & Retrieval")
 
 
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported right now")
 
    # Save the upload to a temp file so PyMuPDF/Tesseract can read it from disk
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
 
    try:
        document_id = ingest_document(tmp_path, file.filename)
    finally:
        os.remove(tmp_path)
 
    return {"document_id": document_id, "filename": file.filename}
 
 
class SearchRequest(BaseModel):
    document_id: int
    query: str
 
 
@app.post("/search")
async def search_document(request: SearchRequest):
    candidates = hybrid_retrieve(request.document_id, request.query)
    top_chunks = rerank(request.query, candidates)
 
    return {
        "query": request.query,
        "results": [
            {
                "text": c["text"],
                "start_offset": c["start_offset"],
                "end_offset": c["end_offset"],
                "rerank_score": c.get("rerank_score"),
            }
            for c in top_chunks
        ],
    }
 
 
@app.get("/health")
async def health():
    return {"status": "ok"}
