from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

from .indexing import BM25Index, DenseIndex, Embedder
from .models import Chunk, RetrievalResult, is_substantive_chunk
from .query import (
    QueryPlan,
    QueryUnderstanding,
    architecture_scope_adjustment,
    constraint_alignment,
    defined_term,
    definition_target,
    evidence_scope_adjustment,
    is_broad_architecture_query,
    is_broad_procedure_query,
    requires_cross_spec_evidence,
)
from .text import lexical_entailment_score, tokenize


@dataclass(frozen=True)
class RetrievalFilters:
    release: int | None = None
    spec_number: str | None = None
    releases: tuple[int, ...] = ()


class CrossEncoderReranker:
    """Offline lexical baseline with the same interface as a production cross-encoder."""
    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        query_tokens = set(tokenize(query, drop_stopwords=True))
        values: list[float] = []
        for chunk in chunks:
            body = f"{chunk.section_title} {chunk.text} {' '.join(chunk.acronym_expansions.values())}"
            coverage = lexical_entailment_score(query, body)
            exact = sum(1 for token in query_tokens if token in chunk.text.lower()) / max(len(query_tokens), 1)
            values.append(min(1.0, 0.7 * coverage + 0.3 * exact))
        return values


def round_robin_indices(ranked_lists: list[list[int]], budget: int) -> list[int]:
    """Fairly merge per-facet rankings without allowing one facet to dominate."""
    if budget <= 0:
        budget = sum(len(items) for items in ranked_lists)
    output: list[int] = []
    seen: set[int] = set()
    for rank in range(max((len(items) for items in ranked_lists), default=0)):
        for items in ranked_lists:
            if rank >= len(items) or items[rank] in seen:
                continue
            seen.add(items[rank])
            output.append(items[rank])
            if len(output) >= budget:
                return output
    return output


def clause_family(chunk: Chunk, query: str, intent: str) -> tuple[str, int, str]:
    """Group passages under a stable clause before final passage selection."""
    parts = chunk.clause.split(".")
    broad = (
        intent == "architecture" and is_broad_architecture_query(query)
    ) or (
        intent == "procedure" and is_broad_procedure_query(query)
    )
    depth = min(3, len(parts)) if broad else len(parts)
    return chunk.spec_number, chunk.release, ".".join(parts[:depth])


def _bounded(value: float) -> float:
    return max(0.0, min(1.0, value))


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], glossary: dict[str, str] | None = None, embedder: Embedder | None = None, reranker: CrossEncoderReranker | None = None, dense_index=None, sparse_index=None):
        self.chunks = chunks
        self.dense = dense_index or DenseIndex(chunks, embedder)
        self.sparse = sparse_index or BM25Index(chunks)
        self.reranker = reranker or CrossEncoderReranker()
        self.query_understanding = QueryUnderstanding(
            glossary or {},
            {c.release for c in chunks},
            {(c.spec_number, c.release) for c in chunks},
        )

    def _allowed(self, filters: RetrievalFilters, allow_figures: bool = False) -> set[int]:
        return {i for i, chunk in enumerate(self.chunks)
                if is_substantive_chunk(chunk, allow_figures=allow_figures)
                and (filters.release is None or chunk.release == filters.release)
                and (not filters.releases or chunk.release in filters.releases)
                and (filters.spec_number is None or chunk.spec_number == filters.spec_number)}

    def search(self, query: str, filters: RetrievalFilters | None = None, top_k: int = 5, candidates: int = 30, rrf_k: int = 60) -> tuple[QueryPlan, list[RetrievalResult]]:
        plan = self.query_understanding.understand(query)
        if filters is None:
            filters = RetrievalFilters(release=plan.release, spec_number=plan.spec_number, releases=plan.requested_releases)
        else:
            effective_spec = filters.spec_number or plan.spec_number
            effective_releases = filters.releases or plan.requested_releases
            effective_release = filters.release
            if effective_release is None and not effective_releases:
                if plan.requested_releases:
                    effective_release = plan.release
                elif effective_spec:
                    available = [
                        chunk.release for chunk in self.chunks
                        if chunk.spec_number == effective_spec
                    ]
                    effective_release = max(available) if available else None
                else:
                    effective_release = plan.release
            filters = RetrievalFilters(effective_release, effective_spec, effective_releases)
            plan = replace(
                plan,
                release=effective_release if not effective_releases else plan.release,
                release_assumed=(filters.release is not None and not plan.requested_releases),
                spec_number=effective_spec,
            )
        if plan.intent == "list":
            top_k, candidates = max(top_k, 16), max(candidates, 60)
        elif plan.intent in {"architecture", "comparison", "procedure"}:
            top_k, candidates = max(top_k, 10), max(candidates, 60)
        allowed = self._allowed(filters, allow_figures=plan.intent == "architecture")
        aggregate: dict[int, dict[str, float | str]] = defaultdict(lambda: {"dense": 0.0, "sparse": 0.0, "fusion": 0.0, "subquery": ""})
        facet_hits: dict[int, set[str]] = defaultdict(set)
        facet_rankings: list[list[int]] = []
        facet_scores: dict[int, float] = defaultdict(float)
        for subquery in plan.subqueries:
            dense = self.dense.search(subquery, allowed, candidates)
            sparse = self.sparse.search(subquery, allowed, candidates)
            local_fusion: dict[int, float] = defaultdict(float)
            for label, ranked in (("dense", dense), ("sparse", sparse)):
                for rank, (index, score) in enumerate(ranked, 1):
                    aggregate[index][label] = max(float(aggregate[index][label]), score)
                    aggregate[index]["fusion"] = float(aggregate[index]["fusion"]) + 1.0 / (rrf_k + rank)
                    aggregate[index]["subquery"] = subquery
                    facet_hits[index].add(subquery)
                    local_fusion[index] += 1.0 / (rrf_k + rank)
            local = sorted(local_fusion, key=lambda i: (-local_fusion[i], i))
            if len(plan.subqueries) > 1 and local:
                # Independently rerank a bounded pool for each query facet. This
                # preserves facet coverage without multiplying the full global
                # rerank cost by the number of facets.
                local = local[: min(16, candidates)]
                try:
                    local_model_scores = self.reranker.score(subquery, [self.chunks[i] for i in local])
                except Exception:
                    local_model_scores = [lexical_entailment_score(subquery, self.chunks[i].text) for i in local]
                ranked_local: list[tuple[float, int]] = []
                for index, model_score in zip(local, local_model_scores):
                    chunk = self.chunks[index]
                    evidence = f"{chunk.section_title} {chunk.text}"
                    lexical = lexical_entailment_score(subquery, evidence)
                    alignment, contradiction = constraint_alignment(plan.original, evidence)
                    scope = evidence_scope_adjustment(
                        plan.original, chunk.text, chunk.section_title, chunk.element_type, plan.intent
                    )
                    if plan.intent == "architecture":
                        architecture_scope = architecture_scope_adjustment(
                            plan.original, chunk.text, chunk.section_title, chunk.element_type
                        )
                        scope += max(-0.45, min(0.12, 0.25 * architecture_scope))
                    score = _bounded(0.65 * model_score + 0.20 * lexical + 0.15 * alignment + scope)
                    if contradiction:
                        score *= 0.35
                    facet_scores[index] = max(facet_scores[index], score)
                    ranked_local.append((score, index))
                ranked_local.sort(key=lambda item: (-item[0], self.chunks[item[1]].id))
                facet_rankings.append([index for _, index in ranked_local])
        globally_fused = sorted(aggregate, key=lambda i: (-float(aggregate[i]["fusion"]), i))[:candidates]
        if facet_rankings:
            fair = round_robin_indices(facet_rankings, candidates)
            seen_fair = set(fair)
            fused = (fair + [index for index in globally_fused if index not in seen_fair])[:candidates]
        else:
            fused = globally_fused
        model_scores = self.reranker.score(plan.original, [self.chunks[i] for i in fused])
        individual_scores: list[float] = []
        for index, model_score in zip(fused, model_scores):
            chunk = self.chunks[index]
            evidence = f"{chunk.section_title} {chunk.text}"
            lexical = lexical_entailment_score(plan.original, evidence)
            alignment, contradiction = constraint_alignment(plan.original, evidence)
            if facet_rankings:
                adjusted = 0.50 * model_score + 0.20 * lexical + 0.15 * alignment + 0.15 * facet_scores[index]
            else:
                adjusted = 0.60 * model_score + 0.25 * lexical + 0.15 * alignment
            adjusted += evidence_scope_adjustment(
                plan.original, chunk.text, chunk.section_title, chunk.element_type, plan.intent
            )
            if plan.intent == "architecture":
                architecture_scope = architecture_scope_adjustment(
                    plan.original, chunk.text, chunk.section_title, chunk.element_type
                )
                adjusted += max(-0.45, min(0.12, 0.25 * architecture_scope))
            target = definition_target(plan.original) if plan.intent == "definition" else None
            candidate_term = defined_term(chunk.text) if target else None
            if target and candidate_term == target:
                adjusted += 0.35
            elif target and candidate_term and candidate_term != target:
                adjusted *= 0.15
            individual_scores.append(_bounded(adjusted * (0.35 if contradiction else 1.0)))
        family_members: dict[tuple[str, int, str], list[int]] = defaultdict(list)
        for position, index in enumerate(fused):
            family_members[clause_family(self.chunks[index], plan.original, plan.intent)].append(position)
        family_scores: dict[tuple[str, int, str], float] = {}
        for family, positions in family_members.items():
            unique_facets = {
                facet
                for position in positions
                for facet in facet_hits[fused[position]]
            }
            substantive_texts = sum(
                self.chunks[fused[position]].element_type != "figure"
                for position in positions
            )
            support_bonus = min(0.12, 0.04 * max(0, len(unique_facets) - 1) + 0.02 * min(3, substantive_texts))
            family_scores[family] = _bounded(max(individual_scores[position] for position in positions) + support_bonus)
        scores = [
            _bounded(
                0.78 * individual_scores[position]
                + 0.22 * family_scores[clause_family(self.chunks[index], plan.original, plan.intent)]
            )
            for position, index in enumerate(fused)
        ]
        results = [RetrievalResult(self.chunks[index], float(aggregate[index]["dense"]), float(aggregate[index]["sparse"]), float(aggregate[index]["fusion"]), score, str(aggregate[index]["subquery"])) for index, score in zip(fused, scores)]
        results.sort(key=lambda item: (-item.rerank_score, -item.fusion_score, item.chunk.id))
        selected = results[:top_k]
        if facet_rankings and selected:
            # Guarantee that each deterministic facet contributes its best hit
            # when the context budget permits, while retaining the strongest
            # global result in position zero for the confidence gate.
            heads = [self.chunks[items[0]].id for items in facet_rankings if items]
            by_id = {item.chunk.id: item for item in results}
            selected_ids = {item.chunk.id for item in selected}
            for head in dict.fromkeys(heads):
                if head in selected_ids or head not in by_id:
                    continue
                replace_at = next(
                    (i for i in range(len(selected) - 1, 0, -1) if selected[i].chunk.id not in heads),
                    None,
                )
                if replace_at is None:
                    break
                selected_ids.discard(selected[replace_at].chunk.id)
                selected[replace_at] = by_id[head]
                selected_ids.add(head)
        if requires_cross_spec_evidence(plan.original) and filters.spec_number is None:
            # An explicit cross-spec question must expose evidence diversity to
            # generation. Reserve the strongest result from each available spec
            # instead of letting one large specification consume every slot.
            strongest_by_spec: dict[str, RetrievalResult] = {}
            for item in results:
                strongest_by_spec.setdefault(item.chunk.spec_number, item)
            required = list(strongest_by_spec.values())[: min(3, top_k)]
            selected_ids = {item.chunk.id for item in selected}
            for item in required:
                if item.chunk.id in selected_ids:
                    continue
                replace_at = next(
                    (
                        index for index in range(len(selected) - 1, 0, -1)
                        if sum(
                            existing.chunk.spec_number == selected[index].chunk.spec_number
                            for existing in selected
                        ) > 1
                    ),
                    None,
                )
                if replace_at is None:
                    break
                selected_ids.discard(selected[replace_at].chunk.id)
                selected[replace_at] = item
                selected_ids.add(item.chunk.id)
        return plan, selected
