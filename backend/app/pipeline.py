"""
The full ingestion pipeline for one uploaded document:
upload -> extract text (+ OCR fallback) -> chunk -> embed -> store.
 
This is the function T's generation/chat code will run BEFORE it does
anything else — a document must be ingested before it can be queried.
"""
from app.ingestion.pdf_parser import extract_text_with_offsets, needs_ocr
from app.ingestion.ocr import ocr_pdf_with_offsets
from app.chunking.chunker import chunk_text
from app.embeddings.embedder import embed_texts
from app.retrieval.vector_store import insert_document, insert_chunks
 
 
def ingest_document(pdf_path: str, filename: str) -> int:
    # 1. Try normal text extraction first
    full_text, pages = extract_text_with_offsets(pdf_path)
 
    # 2. Fall back to OCR if the PDF has no text layer (i.e. it's scanned)
    if needs_ocr(pages):
        full_text, pages = ocr_pdf_with_offsets(pdf_path)
 
    # 3. Chunk the text, preserving offsets
    chunks = chunk_text(full_text)
 
    # 4. Embed each chunk
    embeddings = embed_texts([c.text for c in chunks])
 
    # 5. Store document + chunks + embeddings in Postgres
    document_id = insert_document(filename)
    insert_chunks(document_id, chunks, embeddings)
 
    return document_id
