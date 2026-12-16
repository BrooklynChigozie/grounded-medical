"""
Splits extracted document text into chunks, keeping each chunk's exact
start/end offset in the original text. This offset is what the citation
validator and frontend highlighter rely on later — never lose it.
 
Chunking strategy: split on blank lines (paragraph breaks) first, since
medical reports are usually structured that way (one finding/section per
paragraph). If a "paragraph" is too long, it's further split into
overlapping windows so no chunk exceeds max_chunk_chars.
"""
from dataclasses import dataclass
 
 
@dataclass
class Chunk:
    index: int
    text: str
    start_offset: int
    end_offset: int
 
 
def chunk_text(full_text: str, max_chunk_chars: int = 800, overlap_chars: int = 100) -> list[Chunk]:
    chunks: list[Chunk] = []
    chunk_index = 0
 
    # Step 1: split on paragraph breaks, tracking offsets manually
    paragraphs = []
    cursor = 0
    for para in full_text.split("\n\n"):
        start = full_text.index(para, cursor) if para else cursor
        end = start + len(para)
        paragraphs.append((para, start, end))
        cursor = end
 
    # Step 2: for each paragraph, either keep as one chunk or split further
    for para_text, para_start, para_end in paragraphs:
        stripped = para_text.strip()
        if not stripped:
            continue
 
        if len(stripped) <= max_chunk_chars:
            chunks.append(Chunk(
                index=chunk_index,
                text=stripped,
                start_offset=para_start,
                end_offset=para_end,
            ))
            chunk_index += 1
        else:
            # Sliding window over the long paragraph
            pos = 0
            while pos < len(stripped):
                window_end = min(pos + max_chunk_chars, len(stripped))
                window_text = stripped[pos:window_end]
                chunks.append(Chunk(
                    index=chunk_index,
                    text=window_text,
                    start_offset=para_start + pos,
                    end_offset=para_start + window_end,
                ))
                chunk_index += 1
                if window_end == len(stripped):
                    break
                pos = window_end - overlap_chars  # step back for overlap
 
    return chunks
