from dataclasses import dataclass, field
from typing import List
import numpy as np


@dataclass
class PageContent:
    page_number: int
    text: str


@dataclass
class DocumentChunk:
    chunk_id: str
    source_filename: str
    page_number: int
    chunk_index: int
    text: str


@dataclass
class ProcessedDocument:
    filename: str
    fingerprint: str
    num_pages: int
    chunks: List[DocumentChunk] = field(default_factory=list)


@dataclass
class DocumentIndex:
    document_fingerprint: str
    source_filename: str
    chunk_ids: List[str]
    embeddings: np.ndarray