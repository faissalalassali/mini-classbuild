import hashlib
from pathlib import Path
from typing import List, Union

from .chunker import chunk_pages
from .models import PageContent, ProcessedDocument


def _open_pdf_reader(pdf_path: Path):
    try:
        from pypdf import PdfReader  # type: ignore
        return PdfReader(str(pdf_path))
    except ImportError:
        from PyPDF2 import PdfReader  # type: ignore
        return PdfReader(str(pdf_path))


def compute_file_fingerprint(pdf_path: Path) -> str:
    hasher = hashlib.sha256()
    with pdf_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def extract_pdf_pages(pdf_path: Union[str, Path]) -> List[PageContent]:
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    reader = _open_pdf_reader(path)
    pages: List[PageContent] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        pages.append(PageContent(page_number=idx, text=raw_text))
    return pages


def process_pdf(
    pdf_path: Union[str, Path],
    chunk_size: int = 800,
    overlap: int = 120,
) -> ProcessedDocument:
    path = Path(pdf_path)
    fingerprint = compute_file_fingerprint(path)
    pages = extract_pdf_pages(path)
    chunks = chunk_pages(
        pages=pages,
        source_filename=path.name,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    return ProcessedDocument(
        filename=path.name,
        fingerprint=fingerprint,
        num_pages=len(pages),
        chunks=chunks,
    )