"""
OCR fallback for scanned medical reports (no text layer in the PDF).
Rasterizes each page to an image, then runs Tesseract on it.
 
Requires the tesseract binary installed on the system (see README),
not just the pytesseract Python package.
"""
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
 
 
def ocr_pdf_with_offsets(pdf_path: str, dpi: int = 200):
    """
    Same return shape as pdf_parser.extract_text_with_offsets, but works
    on scanned/image-only PDFs by rasterizing + running OCR per page.
    """
    doc = fitz.open(pdf_path)
    full_text = ""
    pages = []
 
    zoom = dpi / 72  # PyMuPDF's default is 72 DPI
    matrix = fitz.Matrix(zoom, zoom)
 
    for page_number, page in enumerate(doc, start=1):
        pix = page.get_pixmap(matrix=matrix)
        image = Image.open(io.BytesIO(pix.tobytes("png")))
 
        page_text = pytesseract.image_to_string(image)
        has_text = len(page_text.strip()) > 0
 
        start_offset = len(full_text)
        full_text += page_text
        end_offset = len(full_text)
 
        pages.append({
            "page_number": page_number,
            "start_offset": start_offset,
            "end_offset": end_offset,
            "has_text": has_text,
        })
        full_text += "\n"
 
    doc.close()
    return full_text, pages
