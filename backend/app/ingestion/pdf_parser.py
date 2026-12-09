
"""
Extracts text from a digital (non-scanned) PDF using PyMuPDF.
 
Returns the full text plus a per-page offset map, so any later chunk
can be traced back to an exact position in the original document.
If a page has no extractable text (i.e. it's a scan), it's flagged
so the caller can fall back to OCR (see ocr.py).
"""
import fitz  # PyMuPDF
 
 
def extract_text_with_offsets(pdf_path: str):
    """
    Returns:
        full_text: str — the concatenated text of the whole document
        pages: list of dicts, one per page:
            {
                "page_number": int,
                "start_offset": int,   # position in full_text where this page starts
                "end_offset": int,     # position in full_text where this page ends
                "has_text": bool,      # False means this page is likely scanned/image-only
            }
    """
    doc = fitz.open(pdf_path)
    full_text = ""
    pages = []
 
    for page_number, page in enumerate(doc, start=1):
        page_text = page.get_text("text")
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
 
        # Keep a separator so offsets from different pages don't blur together
        full_text += "\n"
 
    doc.close()
    return full_text, pages
 
 
def needs_ocr(pages: list) -> bool:
    """True if any page had no extractable text layer (i.e. it's scanned)."""
    return any(not p["has_text"] for p in pages)



