from dataclasses import dataclass, field
from typing import List, Optional
from .retriever import SearchResult


@dataclass
class SearchState:
    last_query: str = ""
    active_fingerprint: Optional[str] = None
    results: List[SearchResult] = field(default_factory=list)
    error: Optional[str] = None

    def set_results(self, query: str, fingerprint: str, results: List[SearchResult]) -> None:
        self.last_query = query
        self.active_fingerprint = fingerprint
        self.results = results
        self.error = None

    def set_error(self, query: str, error: str) -> None:
        self.last_query = query
        self.results = []
        self.error = error

    def clear(self) -> None:
        self.last_query = ""
        self.active_fingerprint = None
        self.results = []
        self.error = None