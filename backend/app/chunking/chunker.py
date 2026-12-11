"""Split extracted pages into overlapping chunks with exact source offsets."""

from dataclasses import dataclass

from app.ingestion.pdf_parser import PageRange

CHUNK_SIZE = 800
OVERLAP = 100


@dataclass(frozen=True)
class Chunk:
    text: str
    start_offset: int
    end_offset: int


def chunk_text(text: str, pages: list[PageRange]) -> list[Chunk]:
    chunks = []
    for page in pages:
        start = page["start_offset"]
        page_end = page["end_offset"]
        while start < page_end:
            end = min(start + CHUNK_SIZE, page_end)
            if end < page_end:
                boundary = max(
                    text.rfind(c, start + CHUNK_SIZE // 2, end) for c in " \n\t"
                )
                if boundary != -1:
                    end = boundary

            span = text[start:end]
            trimmed = span.strip()
            if trimmed:
                first = start + (len(span) - len(span.lstrip()))
                chunks.append(Chunk(trimmed, first, first + len(trimmed)))
            if end == page_end:
                break

            overlap_start = end - OVERLAP
            boundary = text.find(" ", overlap_start, end)
            start = boundary + 1 if boundary != -1 else overlap_start
    return chunks
