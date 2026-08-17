from __future__ import annotations

import re
from dataclasses import dataclass
from collections import defaultdict

from .models import Chunk, RetrievalResult, is_substantive_chunk
from .query import (
    architecture_scope_adjustment,
    evidence_scope_adjustment,
    is_broad_architecture_query,
    is_broad_procedure_query,
)
from .text import tokenize


@dataclass(frozen=True)
class ContextBlock:
    citation: str
    text: str
    chunk_ids: list[str]
    chunk: Chunk


class ContextAssembler:
    def __init__(self, all_chunks: list[Chunk], near_duplicate_threshold: float = 0.92):
        self.all_chunks = all_chunks
        self.threshold = near_duplicate_threshold
        self.by_clause: dict[tuple[str, int, str], list[Chunk]] = defaultdict(list)
        self.by_family: dict[tuple[str, int, str], list[Chunk]] = defaultdict(list)
        self.source_order = {chunk.id: index for index, chunk in enumerate(all_chunks)}
        for chunk in all_chunks:
            self.by_clause[(chunk.spec_number, chunk.release, chunk.clause)].append(chunk)
            parts = chunk.clause.split(".")
            family = ".".join(parts[: min(3, len(parts))])
            self.by_family[(chunk.spec_number, chunk.release, family)].append(chunk)

    @staticmethod
    def _similarity(left: str, right: str) -> float:
        a, b = set(tokenize(left)), set(tokenize(right))
        return len(a & b) / max(len(a | b), 1)

    def assemble(self, results: list[RetrievalResult], expand_parent: bool = True, expand_clause: bool = False, allow_figures: bool = False, max_blocks: int = 8, query: str = "", intent: str = "") -> list[ContextBlock]:
        blocks: list[ContextBlock] = []
        candidates: list[Chunk] = []
        seen: set[str] = set()
        # Preserve all primary retrieval hits before adding clause siblings.
        # Otherwise one early broad clause can consume max_blocks and bury a
        # later, highly specific hit that satisfies an explicit query condition.
        for result in results:
            if result.chunk.id not in seen:
                seen.add(result.chunk.id)
                candidates.append(result.chunk)
        if expand_clause:
            for result in results:
                key = (result.chunk.spec_number, result.chunk.release, result.chunk.clause)
                siblings = list(self.by_clause.get(key, []))
                if intent == "architecture" and is_broad_architecture_query(query):
                    siblings.sort(key=lambda candidate: (
                        -architecture_scope_adjustment(
                            query, candidate.text, candidate.section_title, candidate.element_type
                        ),
                        self.source_order.get(candidate.id, 0),
                    ))
                for candidate in siblings:
                    if candidate.id not in seen:
                        seen.add(candidate.id)
                        candidates.append(candidate)
        if intent == "architecture" and is_broad_architecture_query(query):
            candidates.sort(key=lambda candidate: (
                -architecture_scope_adjustment(
                    query, candidate.text, candidate.section_title, candidate.element_type
                ),
                self.source_order.get(candidate.id, 0),
            ))
            if candidates:
                anchor = max(
                    candidates,
                    key=lambda candidate: architecture_scope_adjustment(
                        query, candidate.text, candidate.section_title, candidate.element_type
                    ),
                )
                anchor_score = architecture_scope_adjustment(
                    query, anchor.text, anchor.section_title, anchor.element_type
                )
                if anchor_score >= 0.25:
                    anchor_key = (anchor.spec_number, anchor.release, anchor.clause)
                    candidates = [
                        candidate for candidate in candidates
                        if (candidate.spec_number, candidate.release, candidate.clause) == anchor_key
                    ]
        if intent == "procedure" and is_broad_procedure_query(query):
            # Anchor the procedure's governing clause family, then expose its
            # initiation/intermediate/outcome siblings. Global top-k alone can
            # retrieve many lexical variants while omitting the terminal step.
            result_families = []
            for result in results:
                parts = result.chunk.clause.split(".")
                key = (
                    result.chunk.spec_number,
                    result.chunk.release,
                    ".".join(parts[: min(3, len(parts))]),
                )
                if key not in result_families:
                    result_families.append(key)
            anchor_key = next((
                key for key in result_families
                if any(
                    candidate.section_title.strip().lower() == "general"
                    and re.search(r"\bprocedure is (?:always )?initiated by the UE\b", candidate.text, re.I)
                    for candidate in self.by_family.get(key, [])
                )
            ), result_families[0] if result_families else None)
            if anchor_key is not None:
                for candidate in self.by_family.get(anchor_key, []):
                    if candidate.id not in seen:
                        seen.add(candidate.id)
                        candidates.append(candidate)

            def procedure_stage_priority(candidate: Chunk) -> int:
                focused = f"{candidate.section_title} {candidate.text}"
                if re.search(r"\bprocedure is (?:always )?initiated by the UE\b", focused, re.I):
                    return 4
                if re.search(r"\bUE\b.*\b(?:sends?|returns?|transmits?)\b.*\bREGISTRATION COMPLETE\b|\bupon receiving a REGISTRATION COMPLETE\b", focused, re.I):
                    return 3
                if re.search(r"\bduring the registration procedure\b.*\b(?:authentication|security)\b|\bnetwork may initiate\b.*\b(?:authentication|security)\b", focused, re.I):
                    return 2
                return 0

            candidates.sort(key=lambda candidate: (
                -procedure_stage_priority(candidate),
                -evidence_scope_adjustment(
                    query, candidate.text, candidate.section_title,
                    candidate.element_type, intent,
                ),
                self.source_order.get(candidate.id, 0),
            ))
        for chunk in candidates:
            if not is_substantive_chunk(chunk, allow_figures=allow_figures):
                continue
            if (
                intent == "architecture"
                and is_broad_architecture_query(query)
                and architecture_scope_adjustment(
                    query, chunk.text, chunk.section_title, chunk.element_type
                ) <= -0.25
            ):
                continue
            if (
                intent == "procedure"
                and is_broad_procedure_query(query)
                and evidence_scope_adjustment(
                    query, chunk.text, chunk.section_title,
                    chunk.element_type, intent,
                ) <= -0.25
            ):
                continue
            related = [chunk]
            if expand_parent and chunk.parent_id:
                parent_clause = chunk.clause.rsplit(".", 1)[0]
                related += [
                    c for c in self.by_clause.get((chunk.spec_number, chunk.release, parent_clause), [])
                    if is_substantive_chunk(c, allow_figures=allow_figures)
                    and not (
                        intent == "procedure"
                        and is_broad_procedure_query(query)
                        and evidence_scope_adjustment(
                            query, c.text, c.section_title,
                            c.element_type, intent,
                        ) <= -0.25
                    )
                ]
            text = "\n".join(dict.fromkeys(c.text for c in related))
            if any(chunk.citation == existing.citation and self._similarity(text, existing.text) >= self.threshold for existing in blocks):
                continue
            blocks.append(ContextBlock(chunk.citation, text, [c.id for c in related], chunk))
            if len(blocks) >= max_blocks:
                break
        return blocks

    @staticmethod
    def render(blocks: list[ContextBlock]) -> str:
        return "\n\n".join(f"SOURCE {block.citation}\n{block.text}" for block in blocks)
