from __future__ import annotations

from dataclasses import replace
from time import perf_counter

from .context import ContextAssembler
from .gating import REFUSAL, ConfidenceGate
from .generation import GroundedGenerator
from .models import Answer, Chunk
from .retrieval import CrossEncoderReranker, HybridRetriever, RetrievalFilters
from .indexing import Embedder
from .text import lexical_entailment_score
from .verification import GroundednessVerifier


class RAGPipeline:
    def __init__(self, chunks: list[Chunk], glossary: dict[str, str] | None = None, generator: GroundedGenerator | None = None, verifier: GroundednessVerifier | None = None, gate: ConfidenceGate | None = None, embedder: Embedder | None = None, reranker: CrossEncoderReranker | None = None, dense_index=None, sparse_index=None):
        self.chunks = chunks
        self.retriever = HybridRetriever(chunks, glossary, embedder=embedder, reranker=reranker, dense_index=dense_index, sparse_index=sparse_index)
        self.assembler = ContextAssembler(chunks)
        self.generator = generator or GroundedGenerator()
        self.verifier = verifier or GroundednessVerifier()
        self.gate = gate or ConfidenceGate()

    def answer(self, query: str, release: int | None = None, spec_number: str | None = None) -> Answer:
        started = perf_counter()
        requested_filters = RetrievalFilters(release, spec_number) if release or spec_number else None
        plan, results = self.retriever.search(query, requested_filters)
        retrieval_ms = (perf_counter() - started) * 1000
        diagnostics = {
            "query_plan": {"release": plan.release, "release_assumed": plan.release_assumed and release is None, "spec_number": plan.spec_number, "subqueries": plan.subqueries, "intent": plan.intent, "constraints": plan.constraints},
            "retrieval_ms": round(retrieval_ms, 2),
            "retrieval": [{"chunk_id": item.chunk.id, "dense": item.dense_score, "sparse": item.sparse_score, "fusion": item.fusion_score, "rerank": item.rerank_score} for item in results],
            "retrieved_specifications": sorted({item.chunk.spec_number for item in results}),
        }
        first_gate = self.gate.retrieval_decision(results, plan.intent)
        if not first_gate.allowed:
            diagnostics["total_ms"] = round((perf_counter() - started) * 1000, 2)
            return Answer(REFUSAL, True, first_gate.reason, assumed_release=plan.release if plan.release_assumed and release is None else None, diagnostics=diagnostics)
        structured = plan.intent in {"list", "architecture"}
        blocks = self.assembler.assemble(
            results,
            expand_parent=not structured,
            expand_clause=structured,
            allow_figures=plan.intent == "architecture",
            max_blocks=32 if plan.intent == "list" else 12 if plan.intent == "architecture" else 8,
            query=plan.original,
            intent=plan.intent,
        )
        try:
            raw = self.generator.generate(query, blocks)
            verified = self.verifier.verify(raw, blocks, allow_figures=plan.intent == "architecture")
        except Exception as exc:
            diagnostics["total_ms"] = round((perf_counter() - started) * 1000, 2)
            return Answer(REFUSAL, True, f"generation or verification stage unavailable: {type(exc).__name__}", assumed_release=plan.release if plan.release_assumed and release is None else None, diagnostics=diagnostics)
        second_gate = self.gate.verification_decision(verified)
        if not second_gate.allowed:
            diagnostics.update({"verified_ratio": verified.retained_ratio, "total_ms": round((perf_counter() - started) * 1000, 2)})
            return Answer(REFUSAL, True, second_gate.reason, verdicts=verified.verdicts, assumed_release=plan.release if plan.release_assumed and release is None else None, diagnostics=diagnostics)
        semantic_relevance = None
        try:
            candidate = replace(results[0].chunk, text=verified.text, section_title="Candidate answer", acronym_expansions={})
            semantic_relevance = self.retriever.reranker.score(plan.original, [candidate])[0]
            diagnostics["answer_semantic_relevance"] = round(float(semantic_relevance), 4)
        except Exception:
            # The independent lexical relevance gate remains available if a
            # model reranker cannot score the final answer.
            pass
        answer_gate = self.gate.answer_decision(query, verified, plan.intent, semantic_relevance)
        if not answer_gate.allowed:
            diagnostics.update({"verified_ratio": verified.retained_ratio, "answer_gate": answer_gate.reason, "total_ms": round((perf_counter() - started) * 1000, 2)})
            return Answer(REFUSAL, True, answer_gate.reason, verdicts=verified.verdicts, assumed_release=plan.release if plan.release_assumed and release is None else None, diagnostics=diagnostics)
        by_id = {chunk.id: chunk for chunk in self.chunks}
        source_ids = list(dict.fromkeys(
            chunk_id for verdict in verified.verdicts if verdict.entailed
            for chunk_id in verdict.evidence_chunk_ids
        ))
        sources = [by_id[chunk_id] for chunk_id in source_ids if chunk_id in by_id]
        releases_by_clause: dict[tuple[str, str], set[tuple[int, str]]] = {}
        for result in results:
            key = (result.chunk.spec_number, result.chunk.clause)
            releases_by_clause.setdefault(key, set()).add((result.chunk.release, result.chunk.text))
        conflict = any(len({text for _, text in values}) > 1 and len({rel for rel, _ in values}) > 1 for values in releases_by_clause.values())
        diagnostics.update({"verified_ratio": verified.retained_ratio, "total_ms": round((perf_counter() - started) * 1000, 2)})
        return Answer(verified.text, False, sources=sources, verdicts=verified.verdicts, assumed_release=plan.release if plan.release_assumed and release is None else None, release_conflict=conflict, diagnostics=diagnostics)
