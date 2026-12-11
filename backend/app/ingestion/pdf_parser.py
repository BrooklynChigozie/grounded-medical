"""Read PDF text and preserve character ranges for each page."""

from collections.abc import Callable
from typing import TypedDict

import fitz

MAX_PDF_PAGES = 50


class PageRange(TypedDict):
    page_number: int
    start_offset: int
    end_offset: int
    has_text: bool


class InvalidPDF(ValueError):
    pass


class PDFTooLarge(InvalidPDF):
    pass


def extract_text_with_offsets(
    pdf_path: str, *, ocr_page: Callable[[fitz.Page], str] | None = None
) -> tuple[str, list[PageRange]]:
    parts: list[str] = []
    pages: list[PageRange] = []
    offset = 0

    with fitz.open(pdf_path) as document:
        if not document.is_pdf or document.needs_pass or not len(document):
            raise InvalidPDF("Supply an unlocked PDF with at least one page.")
        if len(document) > MAX_PDF_PAGES:
            raise PDFTooLarge(f"Supply a PDF with at most {MAX_PDF_PAGES} pages.")

        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text("text")
            has_text = bool(page_text.strip())
            if not has_text and ocr_page is not None:
                page_text = ocr_page(page)
                has_text = bool(page_text.strip())
            end_offset = offset + len(page_text)
            pages.append(
                {
                    "page_number": page_number,
                    "start_offset": offset,
                    "end_offset": end_offset,
                    "has_text": has_text,
                }
            )
            parts.append(page_text)
            offset = end_offset + 1

    return "\n".join(parts) + "\n", pages


def needs_ocr(pages: list[PageRange]) -> bool:
    return any(not page["has_text"] for page in pages)
