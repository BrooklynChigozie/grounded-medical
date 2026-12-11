"""Extract, index, and save one PDF."""

import fitz
import pytesseract

from app.chunking.chunker import chunk_text
from app.embeddings.embedder import embed_texts
from app.ingestion.ocr import ocr_page
from app.ingestion.pdf_parser import InvalidPDF, PDFTooLarge, extract_text_with_offsets
from app.retrieval.vector_store import insert_document

MAX_DOCUMENT_CHARS = 120_000


class OCRUnavailable(RuntimeError):
    pass


def _read_scanned_page(page: fitz.Page) -> str:
    try:
        return ocr_page(page)
    except (
        pytesseract.TesseractNotFoundError,
        pytesseract.TesseractError,
        RuntimeError,
    ) as exc:
        raise OCRUnavailable("PDF OCR could not complete.") from exc


def ingest_document(pdf_path: str, filename: str) -> int:
    try:
        full_text, pages = extract_text_with_offsets(
            pdf_path, ocr_page=_read_scanned_page
        )
    except (fitz.FileDataError, fitz.EmptyFileError) as exc:
        raise InvalidPDF("The uploaded PDF could not be read.") from exc

    if not full_text.strip():
        raise InvalidPDF("The PDF contains no readable text.")
    if len(full_text) > MAX_DOCUMENT_CHARS:
        raise PDFTooLarge(f"Extracted text exceeds {MAX_DOCUMENT_CHARS:,} characters.")

    chunks = chunk_text(full_text, pages)
    embeddings = embed_texts([chunk.text for chunk in chunks])
    return insert_document(filename, full_text, pages, chunks, embeddings)
