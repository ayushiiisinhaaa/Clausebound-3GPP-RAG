from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree as ET

from .models import Chunk, DocumentMetadata
from .glossary import matching_expansions, sanitize_glossary, valid_acronym_key

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
CLAUSE_RE = re.compile(r"^\s*(?P<clause>\d+(?:\.\d+)*(?:[A-Za-z])?|[A-Z](?:\.\d+)*(?:[A-Z])?)\s+(?P<title>\S.*)$")
STYLED_CLAUSE_RE = re.compile(r"^\s*(?P<clause>\d+(?:\.\d+)*(?:[A-Za-z](?=[A-Z]))?|[A-Z]\.\d+(?:\.\d+)*)(?P<title>\D.*)$")
ANNEX_RE = re.compile(r"^Annex\s+(?P<clause>[A-Z])\s*(?:\([^)]*\))?\s*:\s*(?P<title>.*)$", re.I)
FIGURE_RE = re.compile(r"^\s*Figure\s+([A-Z]?\d+(?:\.\d+)*(?:-\d+)?)", re.I)
ASN1_HINT_RE = re.compile(r"(::=|DEFINITIONS\s+(?:AUTOMATIC\s+)?TAGS|BEGIN\s*$|END\s*$)", re.I)
ABBREVIATION_RE = re.compile(r"^\s*([A-Z0-9][A-Z0-9/-]{1,14})\s+(.+?)\s*$")
DOCUMENT_VERSION_RE = re.compile(r"\bV(\d+\.\d+\.\d+)\b")
PUBLICATION_RE = re.compile(r"\((20\d{2}-\d{2})\)")
FILENAME_RE = re.compile(r"(?P<number>\d{2})(?P<series>\d{3})[-_](?P<version>[a-z0-9]{2,})", re.I)
MAX_CHUNK_CHARS = 2_400
STRUCTURED_ROW_RE = re.compile(r"^\s*[A-Z][A-Za-z0-9'-]{0,12}\s*\t")


@dataclass(frozen=True)
class ParsedElement:
    kind: str
    text: str
    style: str = ""


def _text(node: ET.Element) -> str:
    return "".join(t.text or "" for t in node.iter(f"{W}t")).strip()


def _paragraph_text(node: ET.Element) -> str:
    values: list[str] = []
    for item in node.iter():
        if item.tag == f"{W}t":
            values.append(item.text or "")
        elif item.tag == f"{W}tab":
            values.append("\t")
        elif item.tag in {f"{W}br", f"{W}cr"}:
            values.append("\n")
    return "".join(values).strip()


def _paragraph_style(node: ET.Element) -> str:
    style = node.find(f"{W}pPr/{W}pStyle")
    return style.attrib.get(f"{W}val", "") if style is not None else ""


def parse_docx(path: Path) -> list[ParsedElement]:
    """Read body elements in document order while preserving tables and code-like blocks."""
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    body = root.find(f"{W}body")
    if body is None:
        return []
    result: list[ParsedElement] = []
    for child in body:
        if child.tag == f"{W}p":
            value = _paragraph_text(child)
            if not value:
                continue
            style = _paragraph_style(child)
            kind = "figure" if FIGURE_RE.match(value) else "code" if ASN1_HINT_RE.search(value) else "text"
            result.append(ParsedElement(kind, value, style))
        elif child.tag == f"{W}tbl":
            rows: list[str] = []
            for row in child.findall(f"{W}tr"):
                cells = [_text(cell).replace("\n", " ") for cell in row.findall(f"{W}tc")]
                rows.append(" | ".join(cells))
            if rows:
                result.append(ParsedElement("table", "\n".join(rows), "Table"))
    return result


def infer_metadata(path: Path, override: dict | None = None) -> DocumentMetadata:
    override = override or {}
    match = FILENAME_RE.search(path.stem)
    number = f"{match.group('number')}.{match.group('series')}" if match else override.get("spec_number", "UNKNOWN")
    raw_version = match.group("version") if match else "unknown"
    version = override.get("version", raw_version.upper())
    if "release" not in override:
        raise ValueError(f"Release is required for {path.name}; provide it in the metadata manifest")
    return DocumentMetadata(
        spec_number=override.get("spec_number", number),
        spec_title=override.get("spec_title", path.stem),
        release=int(override["release"]),
        version=version,
        publication_date=override.get("publication_date", ""),
        working_group=override.get("working_group", ""),
        source_path=str(path.resolve()),
        archive_url=override.get("archive_url", ""),
        source_sha256=override.get("sha256", ""),
    )


def _chunk_id(meta: DocumentMetadata, clause: str, kind: str, ordinal: int) -> str:
    raw = f"{meta.spec_number}|{meta.version}|{meta.release}|{clause}|{kind}|{ordinal}"
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def _parent_clause(clause: str) -> str | None:
    return clause.rsplit(".", 1)[0] if "." in clause else None


def _table_row_chunks(text: str) -> list[str]:
    """Split a table into independently retrievable rows with header context."""
    rows = [row.strip() for row in text.splitlines() if row.strip()]
    if len(rows) <= 2:
        return [text.strip()] if text.strip() else []
    header = rows[0]
    return [f"{header}\n{row}" for row in rows[1:]]


def build_glossary(elements: Iterable[ParsedElement]) -> dict[str, str]:
    glossary: dict[str, str] = {}
    in_abbreviations = False
    for element in elements:
        heading = _heading(element)
        if heading:
            _, heading_title = heading
            title = heading_title.lower()
            in_abbreviations = "abbreviation" in title or "acronym" in title
            continue
        if in_abbreviations:
            tab_cells = [cell.strip() for cell in element.text.split("\t")]
            if len(tab_cells) >= 2 and valid_acronym_key(tab_cells[0]):
                glossary[tab_cells[0]] = tab_cells[1]
            elif element.kind == "table":
                for row in element.text.splitlines():
                    cells = [c.strip() for c in row.split("|")]
                    if len(cells) >= 2 and re.fullmatch(r"[A-Z0-9][A-Z0-9/-]{1,14}", cells[0]):
                        glossary[cells[0]] = cells[1]
            else:
                match = ABBREVIATION_RE.match(element.text)
                if match:
                    glossary[match.group(1)] = match.group(2).strip()
    return sanitize_glossary(glossary)


def validate_document_identity(elements: list[ParsedElement], meta: DocumentMetadata) -> DocumentMetadata:
    front_matter = "\n".join(element.text for element in elements[:10])
    version = DOCUMENT_VERSION_RE.search(front_matter)
    if not version:
        raise ValueError(f"Could not verify internal 3GPP version for {meta.source_path}")
    if version.group(1) != meta.version:
        raise ValueError(f"Manifest version {meta.version} does not match internal document version {version.group(1)}")
    publication = PUBLICATION_RE.search(front_matter)
    return replace(meta, publication_date=meta.publication_date or (publication.group(1) if publication else ""))


def chunk_elements(elements: list[ParsedElement], meta: DocumentMetadata, glossary: dict[str, str] | None = None) -> list[Chunk]:
    """Create clause-aligned child chunks. A new heading is the only text boundary."""
    glossary = sanitize_glossary(glossary or {})
    chunks: list[Chunk] = []
    clause, title = "0", "Front matter"
    ordinals: dict[tuple[str, str], int] = {}
    for element in elements:
        heading = _heading(element)
        if heading:
            clause, title = heading
            continue
        # Cover pages, forewords, and table-of-contents rows are provenance
        # metadata, not technical evidence. Do not index them as answer chunks.
        if clause == "0":
            continue
        kind = element.kind
        if "abbreviation" in title.lower() and kind in {"text", "table"}:
            kind = "abbreviation"
        values = _table_row_chunks(element.text) if kind == "table" else [element.text]
        for value in values:
            key = (clause, kind)
            ordinal = ordinals.get(key, 0)
            ordinals[key] = ordinal + 1
            expansions = matching_expansions(value, glossary)
            parent_clause = _parent_clause(clause)
            parent_id = _chunk_id(meta, parent_clause, "parent", 0) if parent_clause else None
            chunks.append(Chunk(
                id=_chunk_id(meta, clause, kind, ordinal), text=value,
                spec_number=meta.spec_number, spec_title=meta.spec_title, release=meta.release,
                version=meta.version, clause=clause, section_title=title, parent_id=parent_id,
                element_type=kind, publication_date=meta.publication_date,
                working_group=meta.working_group, source_path=meta.source_path,
                acronym_expansions=expansions,
                archive_url=meta.archive_url, source_sha256=meta.source_sha256,
            ))
    return _coalesce_chunks(chunks)


def _coalesce_chunks(chunks: list[Chunk], max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    """Merge adjacent prose/code fragments without crossing citation boundaries."""
    merged: list[Chunk] = []
    for chunk in chunks:
        previous = merged[-1] if merged else None
        mergeable_kind = chunk.element_type in {"text", "code"}
        definition_section = "definition" in chunk.section_title.lower()
        same_boundary = bool(
            previous
            and previous.spec_number == chunk.spec_number
            and previous.release == chunk.release
            and previous.clause == chunk.clause
            and previous.element_type == chunk.element_type
        )
        structured_row = bool(STRUCTURED_ROW_RE.match(chunk.text) or (previous and STRUCTURED_ROW_RE.match(previous.text)))
        if mergeable_kind and not definition_section and not structured_row and same_boundary and len(previous.text) + len(chunk.text) + 1 <= max_chars:
            merged[-1] = replace(
                previous,
                text=previous.text + "\n" + chunk.text,
                acronym_expansions=previous.acronym_expansions | chunk.acronym_expansions,
            )
        else:
            merged.append(chunk)
    return merged


def _heading(element: ParsedElement) -> tuple[str, str] | None:
    is_heading_style = element.style.lower().startswith("heading")
    if not is_heading_style:
        return None
    standalone = element.text.strip().lower()
    if standalone in {"foreword", "introduction", "contents", "table of contents", "history", "change history"}:
        return "0", element.text.strip()
    annex = ANNEX_RE.match(element.text) if is_heading_style else None
    if annex:
        return annex.group("clause").upper(), annex.group("title").strip() or f"Annex {annex.group('clause').upper()}"
    match = STYLED_CLAUSE_RE.match(element.text)
    if not match:
        return None
    return match.group("clause"), match.group("title").strip()


def ingest_folder(source: Path, output: Path, manifest_path: Path | None = None) -> list[Chunk]:
    manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path else {}
    documents: list[tuple[Path, DocumentMetadata, list[ParsedElement], dict[str, str]]] = []
    meanings_by_term: dict[str, set[str]] = {}
    if manifest_path:
        paths = []
        source_root = source.resolve()
        for relative in sorted(manifest):
            path = (source / relative).resolve()
            try:
                path.relative_to(source_root)
            except ValueError as exc:
                raise ValueError(f"Manifest path escapes source directory: {relative}") from exc
            if path.suffix.lower() != ".docx" or not path.is_file():
                raise ValueError(f"Manifest DOCX does not exist: {relative}")
            paths.append(path)
    else:
        paths = sorted(source.rglob("*.docx"))
    for path in paths:
        relative = str(path.relative_to(source.resolve())).replace("\\", "/")
        meta = infer_metadata(path, manifest.get(relative, manifest.get(path.name)))
        elements = parse_docx(path)
        meta = validate_document_identity(elements, meta)
        document_glossary = build_glossary(elements)
        for term, meaning in document_glossary.items():
            meanings_by_term.setdefault(term, set()).add(meaning)
        documents.append((path, meta, elements, document_glossary))
    # Chunk expansions are release/document-local. The exported query glossary
    # contains only terms whose meaning agrees across every ingested document.
    consensus_glossary = {
        term: next(iter(meanings)) for term, meanings in meanings_by_term.items()
        if len(meanings) == 1
    }
    chunks = [chunk for _, meta, elements, glossary in documents for chunk in chunk_elements(elements, meta, glossary)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    output.with_suffix(".glossary.json").write_text(json.dumps(consensus_glossary, indent=2), "utf-8")
    output.with_suffix(".documents.json").write_text(json.dumps([asdict(meta) for _, meta, _, _ in documents], indent=2), "utf-8")
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse 3GPP DOCX files into clause-aware JSONL chunks")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    chunks = ingest_folder(args.source, args.output, args.manifest)
    print(f"Wrote {len(chunks)} chunks to {args.output}")


if __name__ == "__main__":
    main()
