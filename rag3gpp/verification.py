from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol

from .context import ContextBlock
from .models import ClaimVerdict, is_substantive_chunk
from .text import lexical_entailment_score

CITATION_RE = re.compile(r"\[(?:TS|TR)\s+(\d{2}\.\d{3})\s+(?:\u00c2?\u00a7)([A-Z0-9][A-Za-z0-9.-]*),\s*Rel-(1[5-8])\]")


class EntailmentJudge(Protocol):
    def entails(self, claim: str, evidence: str) -> tuple[bool, float, str]: ...


@dataclass
class LexicalEntailmentJudge:
    """Conservative offline verifier. Production can inject an NLI or strict LLM judge."""
    threshold: float = 0.72

    def entails(self, claim: str, evidence: str) -> tuple[bool, float, str]:
        score = lexical_entailment_score(claim, evidence)
        return score >= self.threshold, score, "lexical coverage"


@dataclass
class VerificationResult:
    text: str
    verdicts: list[ClaimVerdict]
    retained_ratio: float


class GroundednessVerifier:
    def __init__(self, judge: EntailmentJudge | None = None):
        self.judge = judge or LexicalEntailmentJudge()

    @staticmethod
    def _claims(answer: str) -> list[str]:
        claims: list[str] = []
        for line in (value.strip() for value in answer.splitlines() if value.strip()):
            # Structured table/list rows remain atomic; free prose is checked
            # sentence by sentence so one trailing citation cannot bless a paragraph.
            if re.match(r"^[A-Za-z][A-Za-z0-9'-]*(?:\s*,\s*[A-Za-z][A-Za-z0-9'-]*)*\s*(?:\t|:)", line):
                claims.append(line)
            else:
                claims.extend(value.strip() for value in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line) if value.strip())
        return claims

    @staticmethod
    def _is_verbatim(claim: str, evidence: str) -> bool:
        normalized_claim = " ".join(claim.split())
        normalized_evidence = " ".join(evidence.split())
        return bool(normalized_claim and normalized_claim in normalized_evidence)

    def _check_entailment(self, claim: str, evidence: str) -> tuple[bool, float, str]:
        # The offline generator copies source sentences verbatim. A normalized
        # source-span match is deterministic evidence and avoids NLI errors on
        # 3GPP reference markers such as [150] and figure identifiers.
        if self._is_verbatim(claim, evidence):
            return True, 1.0, "verbatim source match"
        return self.judge.entails(claim, evidence)

    def verify(self, answer: str, blocks: list[ContextBlock], allow_figures: bool = False) -> VerificationResult:
        if answer == "INSUFFICIENT_GROUNDING":
            return VerificationResult("", [], 0.0)
        evidence_by_citation: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
        for block in blocks:
            if is_substantive_chunk(block.chunk, allow_figures=allow_figures):
                # Verify against the focused retrieved chunk first. Parent-expanded
                # context can exceed an NLI model's token window and hide an exact
                # supporting sentence through truncation.
                premises = evidence_by_citation[block.citation]
                candidates = ((block.chunk.text, [block.chunk.id]), (block.text, block.chunk_ids))
                for evidence, chunk_ids in candidates:
                    if not any(existing == evidence for existing, _ in premises):
                        premises.append((evidence, list(chunk_ids)))
        rejected_citations = {
            block.citation for block in blocks
            if not is_substantive_chunk(block.chunk, allow_figures=allow_figures) and block.citation not in evidence_by_citation
        }
        verdicts: list[ClaimVerdict] = []
        retained: list[str] = []
        retained_claims: set[str] = set()
        for sentence in self._claims(answer):
            citations = [match.group(0) for match in CITATION_RE.finditer(sentence)]
            plain_claim = CITATION_RE.sub("", sentence).strip()
            if not citations:
                verdicts.append(ClaimVerdict(plain_claim, [], False, 0.0, "missing citation"))
                continue
            if any(citation in rejected_citations for citation in citations):
                verdicts.append(ClaimVerdict(plain_claim, citations, False, 0.0, "citation references non-substantive front matter or contents"))
                continue
            known = [citation for citation in citations if citation in evidence_by_citation]
            if len(known) != len(citations):
                verdicts.append(ClaimVerdict(plain_claim, citations, False, 0.0, "citation not in supplied context"))
                continue
            citation_checks: list[tuple[bool, float, str, list[str]]] = []
            for citation in known:
                checks = [self._check_entailment(plain_claim, evidence) + (chunk_ids,) for evidence, chunk_ids in evidence_by_citation[citation]]
                citation_checks.append(max(checks, key=lambda check: check[1], default=(False, 0.0, "no evidence", [])))
            # Every citation attached to a claim must independently support it.
            entailed = bool(citation_checks) and all(check[0] for check in citation_checks)
            score = min((check[1] for check in citation_checks), default=0.0)
            evidence_ids = list(dict.fromkeys(chunk_id for check in citation_checks if check[0] for chunk_id in check[3]))
            reason = "; ".join(dict.fromkeys(check[2] for check in citation_checks)) or "no evidence"
            verdicts.append(ClaimVerdict(plain_claim, citations, entailed, score, reason, evidence_ids))
            if entailed:
                normalized_claim = " ".join(plain_claim.lower().split())
                if normalized_claim not in retained_claims:
                    retained_claims.add(normalized_claim)
                    retained.append(sentence)
                else:
                    verdicts.pop()
        ratio = len(retained) / max(len(verdicts), 1)
        return VerificationResult("\n".join(retained), verdicts, ratio)
