"""Read scanned pages with Tesseract while retaining digital text where present."""

from io import BytesIO

import fitz
import pytesseract
from PIL import Image

from app.ingestion.pdf_parser import PageRange, extract_text_with_offsets


def ocr_page(page: fitz.Page, dpi: int = 200) -> str:
    # Cap the raster size for PDFs with unusually large page dimensions.
    zoom = min(dpi / 72, 3000 / max(page.rect.width, page.rect.height))
    pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    with Image.open(BytesIO(pixmap.tobytes("png"))) as image:
        return pytesseract.image_to_string(image, timeout=10)


def ocr_pdf_with_offsets(pdf_path: str, dpi: int = 200) -> tuple[str, list[PageRange]]:
    return extract_text_with_offsets(
        pdf_path, ocr_page=lambda page: ocr_page(page, dpi)
    )
