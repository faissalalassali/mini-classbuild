from dataclasses import dataclass
from typing import List
import numpy as np

from .embeddings import EmbeddingService
from .models import DocumentChunk, DocumentIndex, ProcessedDocument

DEFAULT_TOP_K = 5


@dataclass
class SearchResult:
    chunk_id: str
    source_filename: str
    page_number: int
    chunk_index: int
    score: float
    text: str


def build_index(document: ProcessedDocument, service: EmbeddingService) -> DocumentIndex:
    texts = [c.text for c in document.chunks]
    chunk_ids = [c.chunk_id for c in document.chunks]
    embeddings = service.embed_texts(texts)
    return DocumentIndex(
        document_fingerprint=document.fingerprint,
        source_filename=document.filename,
        chunk_ids=chunk_ids,
        embeddings=embeddings,
    )


def search(
    index: DocumentIndex,
    document: ProcessedDocument,
    query: str,
    service: EmbeddingService,
    top_k: int = DEFAULT_TOP_K,
) -> List[SearchResult]:
    if not document.chunks or index.embeddings.size == 0 or not query.strip():
        return []

    query_vec = service.embed_query(query)
    scores = np.dot(index.embeddings, query_vec)

    k = min(top_k, len(scores))
    top_indices = np.argsort(-scores)[:k]

    chunk_map = {c.chunk_id: c for c in document.chunks}
    results: List[SearchResult] = []

    for idx in top_indices:
        cid = index.chunk_ids[int(idx)]
        chunk: DocumentChunk | None = chunk_map.get(cid)
        if chunk is None:
            continue
        score_val = float(np.clip(scores[int(idx)], 0.0, 1.0))
        results.append(
            SearchResult(
                chunk_id=chunk.chunk_id,
                source_filename=chunk.source_filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                score=score_val,
                text=chunk.text,
            )
        )

    return results