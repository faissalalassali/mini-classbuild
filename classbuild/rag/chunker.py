from typing import Iterable, List
from .models import DocumentChunk, PageContent


def chunk_pages(
    pages: Iterable[PageContent],
    source_filename: str,
    chunk_size: int = 800,
    overlap: int = 120,
) -> List[DocumentChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    chunks: List[DocumentChunk] = []
    step = chunk_size - overlap

    for page in pages:
        cleaned = " ".join(page.text.split())
        if not cleaned:
            continue

        start = 0
        local_idx = 0
        while start < len(cleaned):
            piece = cleaned[start : start + chunk_size].strip()
            if piece:
                chunk_id = f"p{page.page_number}-c{local_idx}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        source_filename=source_filename,
                        page_number=page.page_number,
                        chunk_index=local_idx,
                        text=piece,
                    )
                )
                local_idx += 1
            start += step

    return chunks