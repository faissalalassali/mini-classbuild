from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional
from .models import DocumentIndex, ProcessedDocument


class DocumentState(str, Enum):
    IDLE = "idle"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


@dataclass
class DocumentRecord:
    fingerprint: str
    filename: str
    state: DocumentState = DocumentState.IDLE
    error: Optional[str] = None
    document: Optional[ProcessedDocument] = None
    index: Optional[DocumentIndex] = None


@dataclass
class DocumentTracker:
    records: Dict[str, DocumentRecord] = field(default_factory=dict)

    def start_processing(self, fingerprint: str, filename: str) -> DocumentRecord:
        record = DocumentRecord(
            fingerprint=fingerprint,
            filename=filename,
            state=DocumentState.PROCESSING,
            error=None,
        )
        self.records[fingerprint] = record
        return record

    def mark_indexed(
        self,
        fingerprint: str,
        document: ProcessedDocument,
        index: DocumentIndex,
    ) -> DocumentRecord:
        record = self.records.get(fingerprint) or DocumentRecord(
            fingerprint=fingerprint,
            filename=document.filename,
        )
        record.document = document
        record.index = index
        record.state = DocumentState.INDEXED
        record.error = None
        self.records[fingerprint] = record
        return record

    def mark_failed(self, fingerprint: str, filename: str, error: str) -> DocumentRecord:
        record = self.records.get(fingerprint) or DocumentRecord(
            fingerprint=fingerprint,
            filename=filename,
        )
        record.state = DocumentState.FAILED
        record.error = error
        self.records[fingerprint] = record
        return record

    def get(self, fingerprint: str) -> Optional[DocumentRecord]:
        return self.records.get(fingerprint)