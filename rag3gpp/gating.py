from __future__ import annotations

from dataclasses import dataclass
import re

from .models import RetrievalResult
from .query import (
    constraint_alignment,
    defined_term,
    definition_target,
    is_broad_architecture_query,
    is_broad_procedure_query,
    requires_cross_spec_evidence,
)
from .text import lexical_entailment_score
from .verification import VerificationResult


REFUSAL = "Insufficient grounding in the available 3GPP specifications to answer this question."


@dataclass(frozen=True)
class GateDecision:
    allowed: bool
    reason: str


@dataclass
class ConfidenceGate:
    min_top_rerank: float = 0.34
    min_verified_ratio: float = 0.6
    min_verified_claims: int = 1

    def retrieval_decision(self, results: list[RetrievalResult], intent: str = "fact") -> GateDecision:
        if not results:
            return GateDecision(False, "no retrieval results")
        threshold = max(self.min_top_rerank, {
            "definition": 0.50,
            "list": 0.42,
            "procedure": 0.45,
            "architecture": 0.50,
            "comparison": 0.45,
        }.get(intent, self.min_top_rerank))
        if results[0].rerank_score < threshold:
            return GateDecision(False, f"top rerank score {results[0].rerank_score:.3f} below {intent} threshold {threshold:.3f}")
        return GateDecision(True, "retrieval confidence passed")

    def verification_decision(self, result: VerificationResult) -> GateDecision:
        verified = sum(1 for verdict in result.verdicts if verdict.entailed)
        if verified < self.min_verified_claims:
            return GateDecision(False, "no claims passed groundedness verification")
        if result.retained_ratio < self.min_verified_ratio:
            return GateDecision(False, f"verified claim ratio {result.retained_ratio:.3f} below threshold {self.min_verified_ratio:.3f}")
        return GateDecision(True, "groundedness confidence passed")

    def answer_decision(self, query: str, result: VerificationResult, intent: str, semantic_relevance: float | None = None) -> GateDecision:
        claims = [verdict.claim for verdict in result.verdicts if verdict.entailed]
        if intent == "comparison":
            requested_releases = {int(value) for value in re.findall(r"\brel(?:ease)?[.\- ]*(\d{1,2})\b", query, re.I)}
            answer_releases = {
                int(value) for verdict in result.verdicts if verdict.entailed
                for citation in verdict.citations
                for value in re.findall(r"Rel-(\d{1,2})", citation, re.I)
            }
            if requested_releases and not requested_releases.issubset(answer_releases):
                return GateDecision(False, "comparison does not cite every requested release")
            if re.search(r"\bacross\s+releases?\b", query, re.I) and len(answer_releases) < 2:
                return GateDecision(False, "cross-release comparison requires evidence from at least two releases")
        if intent == "list" and len(claims) < 2:
            return GateDecision(False, "list question requires at least two supported items")
        if claims and all(claim.rstrip().endswith(":") or re.match(r"^(?:the\s+)?description\s+of\b", claim, re.I) for claim in claims):
            return GateDecision(False, "answer contains only introductory boilerplate")
        if intent == "architecture" and claims and all(re.match(r"^Figure\b", claim, re.I) for claim in claims):
            return GateDecision(False, "architecture answer contains only a figure caption")
        if intent == "architecture" and is_broad_architecture_query(query):
            if len(claims) < 2:
                return GateDecision(False, "broad architecture answer requires multiple supported aspects")
            if not any(re.search(
                r"\b(?:connect(?:ed|s)?|interface|reference point|network function|"
                r"control plane|user plane|core network|access network)\b",
                claim,
                re.I,
            ) for claim in claims):
                return GateDecision(False, "broad architecture answer lacks supported topology or interface detail")
            joined_claims = " ".join(claims)
            components = {
                value.upper() for value in re.findall(
                    r"\b(?:UE|AMF|SMF|UPF|AUSF|UDM|PCF|NSSF|NEF|NRF|AF|"
                    r"NG[-\s]?RAN|RAN|5G Core Network|Access Network)\b",
                    joined_claims,
                    re.I,
                )
            }
            reference_points = {
                value.upper() for value in re.findall(r"\bN(?:1|2|3|4|6|9|11|12|15)\b", joined_claims, re.I)
            }
            if len(components) < 3 and len(reference_points) < 3:
                return GateDecision(
                    False,
                    "broad architecture evidence lacks indexed diagram topology",
                )
        if requires_cross_spec_evidence(query):
            answer_specs = {
                value for verdict in result.verdicts if verdict.entailed
                for citation in verdict.citations
                for value in re.findall(r"\[(?:TS|TR)\s+(\d{2}\.\d{3})\b", citation, re.I)
            }
            if len(answer_specs) < 2:
                return GateDecision(False, "cross-specification question requires evidence from at least two specifications")
        if intent == "procedure" and re.search(r"\bend[-\s]to[-\s]end\b", query, re.I):
            joined_claims = " ".join(claims)
            stages = {
                "initiation": r"\b(?:initiat(?:e|es|ed|ion)|starts?|triggers?|request message|sends?\s+\w*\s*request)\b",
                "progression": r"\b(?:then|after|before|during|upon|followed by|proceeds?|subsequently)\b",
                "outcome": r"\b(?:registration accept|registration reject|completed?|completion of|successful(?:ly)?|terminates?|final response|outcome)\b",
            }
            missing_stages = [
                stage for stage, pattern in stages.items()
                if not re.search(pattern, joined_claims, re.I)
            ]
            if missing_stages:
                return GateDecision(
                    False,
                    "end-to-end procedure lacks verified " + ", ".join(missing_stages) + " evidence",
                )
        if intent == "procedure" and is_broad_procedure_query(query):
            joined_claims = " ".join(claims)
            if re.search(r"\bregistration\b", query, re.I):
                has_initiation = bool(re.search(
                    r"\b(?:registration procedure is (?:always )?initiated by the UE|"
                    r"UE\b.*\b(?:sends?|transmits?|initiat\w*)\b.*\bREGISTRATION REQUEST)\b",
                    joined_claims,
                    re.I,
                ))
                has_outcome = bool(re.search(
                    r"\b(?:UE\b.*\b(?:sends?|returns?|transmits?)\b.*\bREGISTRATION COMPLETE|"
                    r"upon receiving a REGISTRATION COMPLETE|"
                    r"REGISTRATION ACCEPT\b.*\b(?:received|sent))\b",
                    joined_claims,
                    re.I,
                ))
            else:
                has_initiation = bool(re.search(
                    r"\b(?:initiat(?:e|es|ed|ion)|starts?|triggers?|request message|sends?\s+\w*\s*request)\b",
                    joined_claims,
                    re.I,
                ))
                has_outcome = bool(re.search(
                    r"\b(?:accept(?:ed|s)?|reject(?:ed|s)?|completed?|completion|"
                    r"successful(?:ly)?|terminates?|final response|outcome)\b",
                    joined_claims,
                    re.I,
                ))
            if not has_initiation or not has_outcome:
                missing = [name for name, present in (("initiation", has_initiation), ("outcome", has_outcome)) if not present]
                return GateDecision(
                    False,
                    "broad procedure lacks verified " + ", ".join(missing) + " evidence",
                )
        if intent == "definition":
            target = definition_target(query)
            if target and not any(defined_term(claim) == target for claim in claims):
                return GateDecision(False, f"answer does not define the requested term '{target}'")
        # A high semantic score for one familiar phrase must not mask a wholly
        # unsupported modifier. For example, evidence about "network slicing"
        # cannot answer "weather forecast for network slicing". Reject any
        # consecutive pair of meaningful query terms when neither term occurs
        # anywhere in the verified answer.
        stop = {
            "a", "an", "and", "are", "as", "at", "be", "by", "does", "for",
            "from", "how", "in", "is", "of", "on", "or", "the", "to", "what",
            "when", "where", "which", "who", "why", "with", "defined", "specified",
            "using", "use", "used", "support", "supports",
        }
        if intent == "fact":
            query_terms = [term for term in re.findall(r"[a-z0-9]+", query.lower()) if term not in stop and len(term) > 2]
            answer_compact = "".join(re.findall(r"[a-z0-9]+", " ".join(claims).lower()))
            absent = [term not in answer_compact for term in query_terms]
            if any(absent[index] and absent[index + 1] for index in range(len(absent) - 1)):
                return GateDecision(False, "answer omits a requested multi-term concept")
        coverage, _ = constraint_alignment(query, " ".join(claims))
        if coverage < 1.0:
            return GateDecision(False, f"answer covers only {coverage:.3f} of explicit query constraints")
        relevance_query = definition_target(query) if intent == "definition" else query
        lexical_relevance = lexical_entailment_score(relevance_query or query, " ".join(claims))
        relevance = max(lexical_relevance, semantic_relevance or 0.0)
        if relevance < 0.45:
            return GateDecision(False, f"answer relevance {relevance:.3f} below threshold 0.450")
        return GateDecision(True, "answer relevance and completeness passed")
