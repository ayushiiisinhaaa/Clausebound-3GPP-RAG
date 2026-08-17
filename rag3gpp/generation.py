from __future__ import annotations

import re
import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from .context import ContextBlock
from .query import (
    architecture_scope_adjustment,
    classify_query,
    constraint_alignment,
    defined_term,
    definition_target,
    evidence_scope_adjustment,
    is_broad_architecture_query,
    is_broad_procedure_query,
    query_constraints,
)
from .text import lexical_entailment_score


SYSTEM_PROMPT = """You are the final-language component of a fail-closed 3GPP retrieval system.
Use ONLY the SOURCE blocks supplied below. Never use pretrained knowledge.
Every factual sentence MUST end with one or more citations exactly as supplied, in the form
[TS <number> §<clause>, Rel-<N>]. If the sources do not support an answer, output exactly:
INSUFFICIENT_GROUNDING
Do not merge facts from different releases. Explicitly identify release differences.
Never cite clause 0, front matter, a contents entry, or a page-number listing as evidence.
Answer every explicit condition in the question. Do not substitute a same-PLMN,
untrusted, home-routed, uplink, or other scenario for the requested scenario.
For list questions, state the supported items; never return only an introductory heading.
For an end-to-end procedure, include supported initiation, intermediate progression,
and completion/outcome evidence. Otherwise output INSUFFICIENT_GROUNDING.
Do not add an uncited introduction, conclusion, or explanation.
"""


class TextGenerator(Protocol):
    def generate(self, prompt: str, temperature: float = 0.0) -> str: ...


@dataclass
class ExtractiveGenerator:
    """Safe offline generator: selects evidence sentences and appends their source tags."""
    min_relevance: float = 0.15
    max_claims: int = 6
    max_list_claims: int = 12

    ITEM_RE = re.compile(r"^[A-Za-z][A-Za-z0-9'-]*(?:\s*,\s*[A-Za-z][A-Za-z0-9'-]*)*\s*(?:\t|:)")
    BOILERPLATE_RE = re.compile(
        r"^(?:(?:the\s+)?(?:description|following|list)\s+of|all\s+the\s+details\s+of)\b",
        re.I,
    )
    FIGURE_ID_RE = re.compile(r"\bFigure\s+([A-Z]?\d+(?:\.\d+)*(?:-\d+)?)", re.I)

    @staticmethod
    def _table_rows(text: str) -> list[str]:
        rows = [row.strip() for row in text.splitlines() if row.strip()]
        # Row-level ingestion repeats the header before each data row. A header
        # is retrieval context, not a factual answer by itself.
        return rows[1:] if len(rows) > 1 else rows

    @classmethod
    def _boilerplate(cls, sentence: str) -> bool:
        return sentence.rstrip().endswith(":") or bool(cls.BOILERPLATE_RE.match(sentence.strip()))

    @classmethod
    def _sentences(cls, text: str) -> list[str]:
        stripped = text.strip()
        # Labeled rows are atomic specification items even when their description
        # contains abbreviations or multiple explanatory sentences.
        if cls.ITEM_RE.match(stripped):
            return [stripped]
        protected = stripped.replace("e.g.", "e<dot>g<dot>").replace("i.e.", "i<dot>e<dot>")
        return [value.replace("<dot>", ".").strip() for value in re.split(r"(?<=[.!?])\s+|\n+", protected) if value.strip()]

    def answer(self, query: str, blocks: list[ContextBlock]) -> str:
        intent = classify_query(query)
        message_start_query = bool(re.search(
            r"\b(?:which|what)\s+message\s+(?:starts?|initiates?|begins?|is\s+used\s+to\s+(?:start|initiate|begin))\b",
            query,
            re.I,
        ))
        target_definition = definition_target(query) if intent == "definition" else None
        broad_procedure = intent == "procedure" and is_broad_procedure_query(query)
        broad_registration = broad_procedure and bool(re.search(r"\bregistration\b", query, re.I))
        constraints = query_constraints(query)
        architecture_blocks = blocks
        anchor_figure_ids: set[str] = set()
        if intent == "architecture" and not is_broad_architecture_query(query):
            figures = [block for block in blocks if block.chunk.element_type == "figure"]
            if figures:
                anchor = max(figures, key=lambda block: lexical_entailment_score(query, block.chunk.text))
                anchor_score = lexical_entailment_score(query, anchor.chunk.text)
                if anchor_score >= 0.60:
                    parts = anchor.chunk.clause.split(".")
                    prefix = ".".join(parts[:3]) if len(parts) >= 3 else anchor.chunk.clause
                    architecture_blocks = [
                        block for block in blocks
                        if block.chunk.spec_number == anchor.chunk.spec_number
                        and block.chunk.release == anchor.chunk.release
                        and (block.chunk.clause == prefix or block.chunk.clause.startswith(prefix + "."))
                    ]
                    anchor_figure_ids = set(self.FIGURE_ID_RE.findall(anchor.chunk.text))
        candidates: list[tuple[float, str, str, bool]] = []
        reference_point_query = bool(re.search(r"\breference points?\b", query, re.I))
        for block in architecture_blocks:
            sentences = (
                self._table_rows(block.chunk.text)
                if block.chunk.element_type == "table"
                else self._sentences(block.chunk.text)
            )
            if intent == "architecture" and constraints and block.chunk.element_type != "figure":
                focused_sentences: list[str] = []
                for index, sentence in enumerate(sentences):
                    focused_sentences.append(sentence)
                    alignment, contradiction = constraint_alignment(query, f"{block.chunk.section_title} {sentence}")
                    # At least half of the scenario qualifiers must be carried by
                    # the condition/section. Soft labels such as "LBO" and
                    # "roaming" are usually stated only in the enclosing heading,
                    # while the prose repeats the hard qualifier (for example
                    # "different PLMN"). Contradictions remain an absolute veto.
                    if contradiction or alignment < 0.5 or index + 1 >= len(sentences):
                        continue
                    follow_up = sentences[index + 1]
                    # Specifications commonly put the scenario in one sentence
                    # and its topology consequence in the next (for example,
                    # different PLMNs followed by two separate AMFs). Preserve
                    # that dependency as one independently cited claim.
                    if re.search(
                        r"\b(?:served|registered|connected|routed|interfaces?|reference points?|AMFs?|SMFs?|UPFs?|gateways?)\b",
                        follow_up,
                        re.I,
                    ):
                        _, combined_contradiction = constraint_alignment(
                            query, f"{block.chunk.section_title} {sentence} {follow_up}"
                        )
                        if not combined_contradiction:
                            focused_sentences.append(f"{sentence} {follow_up}")
                sentences = focused_sentences
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) < 8 or self._boilerplate(sentence):
                    continue
                if intent == "procedure" and re.search(
                    r"\b(?:does|do)\s+not\s+(?:show|describe|include)\s+all\s+(?:the\s+)?details\b",
                    sentence,
                    re.I,
                ):
                    continue
                if (
                    intent == "architecture"
                    and is_broad_architecture_query(query)
                    and architecture_scope_adjustment(
                        query, sentence, block.chunk.section_title, block.chunk.element_type
                    ) <= -0.25
                ):
                    continue
                procedure_scope = 0.0
                if broad_procedure:
                    procedure_scope = evidence_scope_adjustment(
                        query, sentence, block.chunk.section_title,
                        block.chunk.element_type, intent,
                    )
                    if procedure_scope <= -0.25:
                        continue
                if reference_point_query and not (
                    re.search(r"\breference points?\b", sentence, re.I)
                    or re.search(r"\bdefined in clause\b", sentence, re.I)
                ):
                    continue
                if (
                    intent == "architecture"
                    and re.search(r"\btrusted\s+non[-\s]3gpp\b", query, re.I)
                    and not re.search(r"\b(?:wireline|W-5GAN|W-AGF|5G-RG|FN-RG)\b", query, re.I)
                    and re.search(r"\b(?:wireline|W-5GAN|W-AGF|5G-RG|FN-RG)\b", f"{block.chunk.section_title} {sentence}", re.I)
                ):
                    # Do not substitute the wireline access family for a TNGF-
                    # based trusted Non-3GPP architecture merely because both
                    # connect to the 5GC.
                    continue
                if message_start_query:
                    # A message catalogue often contains reject, complete, and request
                    # rows with almost identical vocabulary.  For an initiator question,
                    # only an initiating/requesting row is responsive; returning the
                    # neighbouring terminal/error messages is a misleading answer even
                    # though those rows are individually grounded.
                    if not re.search(r"\bmessage\b", sentence, re.I):
                        continue
                    if re.search(r"\b(?:reject|rejected|complete|completion|successful|failure|resume|resumption)\b", sentence, re.I):
                        continue
                    if not re.search(r"\b(?:used\s+to\s+request|requests?|initiates?|starts?|begins?)\b", sentence, re.I):
                        continue
                mentioned_figures = set(self.FIGURE_ID_RE.findall(sentence))
                if anchor_figure_ids and mentioned_figures and mentioned_figures.isdisjoint(anchor_figure_ids):
                    continue
                alignment, contradiction = constraint_alignment(query, f"{block.chunk.section_title} {sentence}")
                if contradiction:
                    continue
                relevance = lexical_entailment_score(query, sentence)
                section_relevance = lexical_entailment_score(query, block.chunk.section_title)
                is_item = bool(self.ITEM_RE.match(sentence))
                score = 0.55 * relevance + 0.20 * section_relevance + 0.20 * alignment
                if broad_procedure:
                    score += procedure_scope
                candidate_definition = defined_term(sentence) if target_definition else None
                if target_definition and candidate_definition and candidate_definition != target_definition:
                    continue
                if target_definition and candidate_definition == target_definition:
                    score += 0.60
                if intent == "list" and is_item:
                    score += 0.20
                if intent == "architecture":
                    score += architecture_scope_adjustment(
                        query, sentence, block.chunk.section_title, block.chunk.element_type
                    )
                    if block.chunk.element_type == "figure":
                        score += 0.15
                    if re.search(r"\b(?:connected|connects?|interface|reference point|served by|routes?|between)\b", sentence, re.I):
                        score += 0.20
                    if len(set(re.findall(r"\b(?:N\d+|N[A-Z][A-Za-z0-9]*)\b", sentence))) >= 2:
                        score += 0.22
                    if re.search(r"\b(?:network function|gateway|access network|core network|UE|PLMN)\b", sentence, re.I):
                        score += 0.08
                    if re.search(r"\b(?:two|multiple|separate)\b", sentence, re.I) and re.search(r"\b[A-Z]{2,}s?\b", sentence):
                        score += 0.25
                    if sentence.lstrip().upper().startswith("NOTE"):
                        score -= 0.15
                if message_start_query and re.search(r"\bused\s+to\s+request\b", sentence, re.I):
                    score += 0.75
                candidates.append((score, sentence, block.citation, is_item))
        ranked = sorted(candidates, key=lambda item: (-item[0], item[1]))
        if intent == "architecture" and is_broad_architecture_query(query):
            described_figures = {
                figure_id
                for _, sentence, _, _ in ranked
                if re.search(r"\b(?:depicts?|represents?|shows?)\b", sentence, re.I)
                for figure_id in self.FIGURE_ID_RE.findall(sentence)
            }
            ranked = [
                item for item in ranked
                if not (
                    re.match(r"^\s*Figure\s+[A-Z]?\d+(?:\.\d+)*(?:-\d+)?\s*:", item[1], re.I)
                    and any(figure_id in described_figures for figure_id in self.FIGURE_ID_RE.findall(item[1]))
                )
            ]
        if intent == "architecture":
            # Prefer a condition plus its adjacent consequence over repeating
            # both the shorter condition and the combined claim.
            ranked = [
                item for item in ranked
                if not any(
                    other[2] == item[2]
                    and other[1] != item[1]
                    and other[1].startswith(item[1] + " ")
                    for other in ranked
                )
            ]
        if target_definition:
            exact = [item for item in ranked if defined_term(item[1]) == target_definition]
            if exact:
                ranked = exact
        if intent == "list" and sum(item[3] for item in ranked) >= 2:
            ranked = [item for item in ranked if item[3]]
        if broad_registration:
            stage_patterns = (
                re.compile(r"\b(?:registration procedure is (?:always )?initiated by the UE|UE\b.*\b(?:sends?|transmits?|initiat\w*)\b.*\bREGISTRATION REQUEST)\b", re.I),
                re.compile(r"\b(?:identification|authentication|security mode control)\b", re.I),
                re.compile(r"\b(?:UE\b.*\b(?:sends?|returns?|transmits?)\b.*\bREGISTRATION COMPLETE|upon receiving a REGISTRATION COMPLETE|REGISTRATION ACCEPT\b.*\b(?:received|sent))\b", re.I),
            )
            staged: list[tuple[float, str, str, bool]] = []
            staged_text: set[str] = set()
            for stage_index, pattern in enumerate(stage_patterns):
                matches = [item for item in ranked if pattern.search(item[1])]
                if stage_index == 1:
                    matches.sort(key=lambda item: (
                        -int(bool(re.search(r"\bduring the registration procedure\b", item[1], re.I))),
                        -int(bool(re.search(r"\bnetwork may initiate\b", item[1], re.I))),
                        -item[0],
                    ))
                elif stage_index == 2:
                    matches.sort(key=lambda item: (
                        -int(bool(re.search(r"\bupon receiving a REGISTRATION COMPLETE\b", item[1], re.I))),
                        -int(bool(re.search(r"\bUE\b.*\b(?:sends?|returns?|transmits?)\b.*\bREGISTRATION COMPLETE\b", item[1], re.I))),
                        -int(bool(re.search(r"\bREGISTRATION ACCEPT\b.*\b(?:received|sent)\b", item[1], re.I))),
                        int(item[1].lstrip().startswith("-")),
                        -item[0],
                    ))
                match = matches[0] if matches else None
                if match is not None:
                    normalized = " ".join(match[1].lower().split())
                    if normalized not in staged_text:
                        staged.append(match)
                        staged_text.add(normalized)
            # A generic registration explanation must be a sequence, not an
            # arbitrary collection of individually grounded registration facts.
            if len(staged) < 2 or not stage_patterns[0].search(staged[0][1]) or not any(stage_patterns[2].search(item[1]) for item in staged):
                return "INSUFFICIENT_GROUNDING"
            ranked = staged
        limit = 1 if message_start_query else self.max_list_claims if intent == "list" else self.max_claims if intent in {"architecture", "comparison", "procedure"} else 1
        selected: list[tuple[float, str, str, bool]] = []
        seen: set[str] = set()
        for item in ranked:
            normalized = " ".join(item[1].lower().split())
            if item[0] < self.min_relevance or normalized in seen:
                continue
            seen.add(normalized)
            selected.append(item)
            if len(selected) >= limit:
                break
        if not selected:
            return "INSUFFICIENT_GROUNDING"
        return "\n".join(f"{sentence} {citation}" for _, sentence, citation, _ in selected)


class GroundedGenerator:
    def __init__(self, provider: TextGenerator | None = None, temperature: float = 0.0):
        if temperature > 0.2:
            raise ValueError("Grounded generation temperature must be <= 0.2")
        self.provider, self.temperature = provider, temperature
        self.extractive = ExtractiveGenerator()

    def build_prompt(self, query: str, blocks: list[ContextBlock]) -> str:
        rendered = "\n\n".join(f"SOURCE {b.citation}\n{b.text}" for b in blocks)
        return f"{SYSTEM_PROMPT}\nQUESTION:\n{query}\n\n{rendered}\n\nANSWER:"

    def generate(self, query: str, blocks: list[ContextBlock]) -> str:
        if not blocks:
            return "INSUFFICIENT_GROUNDING"
        if self.provider is None:
            return self.extractive.answer(query, blocks)
        return self.provider.generate(self.build_prompt(query, blocks), temperature=self.temperature).strip()


@dataclass
class ResponsesAPIGenerator:
    """OpenAI Responses API adapter; all output still passes independent verification."""
    model: str
    api_key: str
    base_url: str = "https://api.openai.com/v1"
    timeout_seconds: int = 60
    transport: Callable[[dict], dict] | None = None

    @staticmethod
    def _output_text(response: dict) -> str:
        if isinstance(response.get("output_text"), str):
            return response["output_text"]
        texts: list[str] = []
        for item in response.get("output", []):
            if item.get("type") != "message":
                continue
            for content in item.get("content", []):
                if content.get("type") in {"output_text", "text"} and isinstance(content.get("text"), str):
                    texts.append(content["text"])
        if not texts:
            raise RuntimeError("Generation provider returned no text output")
        return "\n".join(texts)

    def generate(self, prompt: str, temperature: float = 0.0) -> str:
        if not self.api_key and "api.openai.com" in self.base_url:
            raise RuntimeError("OPENAI_API_KEY is required for the configured generation endpoint")
        payload = {"model": self.model, "input": prompt, "temperature": temperature}
        if self.transport:
            return self._output_text(self.transport(payload))
        request = urllib.request.Request(
            self.base_url.rstrip("/") + "/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json", "User-Agent": "Clausebound/0.1"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                result = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError("Generation provider unavailable") from exc
        return self._output_text(result)
