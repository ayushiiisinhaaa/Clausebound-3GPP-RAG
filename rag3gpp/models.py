from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Literal


ElementType = Literal["text", "table", "code", "figure", "abbreviation"]


@dataclass(frozen=True)
class DocumentMetadata:
    spec_number: str
    spec_title: str
    release: int
    version: str
    publication_date: str = ""
    working_group: str = ""
    source_path: str = ""
    archive_url: str = ""
    source_sha256: str = ""


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    spec_number: str
    spec_title: str
    release: int
    version: str
    clause: str
    section_title: str
    parent_id: str | None
    element_type: ElementType = "text"
    publication_date: str = ""
    working_group: str = ""
    source_path: str = ""
    acronym_expansions: dict[str, str] = field(default_factory=dict)
    archive_url: str = ""
    source_sha256: str = ""

    @property
    def citation(self) -> str:
        return f"[TS {self.spec_number} §{self.clause}, Rel-{self.release}]"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Chunk":
        return cls(**value)


TOC_ROW_RE = re.compile(r"^\s*[A-Z]?\d+(?:\.\d+)*(?:[A-Za-z])?\s*[\t ].*\t\s*\d+\s*$")


def is_substantive_chunk(chunk: Chunk, allow_figures: bool = False) -> bool:
    """Return whether a chunk may be used as factual answer evidence."""
    clause = chunk.clause.strip()
    title = chunk.section_title.strip().lower()
    # A figure caption identifies a visual but does not, by itself, state the
    # architecture or procedure that the visual depicts.
    if chunk.element_type == "figure" and not allow_figures:
        return False
    if not clause or clause == "0" or clause.startswith("0."):
        return False
    if title in {"front matter", "contents", "table of contents", "foreword"}:
        return False
    if "references" in title and (title.startswith("reference") or "normative" in title or "informative" in title):
        return False
    # 3GPP contents entries commonly end with a tab-separated page number.
    if TOC_ROW_RE.match(chunk.text):
        return False
    return True


@dataclass(frozen=True)
class RetrievalResult:
    chunk: Chunk
    dense_score: float = 0.0
    sparse_score: float = 0.0
    fusion_score: float = 0.0
    rerank_score: float = 0.0
    subquery: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["citation"] = self.chunk.citation
        return data


@dataclass
class ClaimVerdict:
    claim: str
    citations: list[str]
    entailed: bool
    score: float
    reason: str = ""
    evidence_chunk_ids: list[str] = field(default_factory=list)


@dataclass
class Answer:
    text: str
    refused: bool
    reason: str = ""
    sources: list[Chunk] = field(default_factory=list)
    verdicts: list[ClaimVerdict] = field(default_factory=list)
    assumed_release: int | None = None
    release_conflict: bool = False
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "refused": self.refused,
            "reason": self.reason,
            "sources": [c.to_dict() | {"citation": c.citation} for c in self.sources],
            "verdicts": [asdict(v) for v in self.verdicts],
            "assumed_release": self.assumed_release,
            "release_conflict": self.release_conflict,
            "diagnostics": self.diagnostics,
        }
