from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .indexing import load_chunks
from .pipeline import RAGPipeline
from .audit import validate_provenance


@dataclass
class EvalMetrics:
    retrieval_precision_at_k: float
    retrieval_recall_at_k: float
    citation_accuracy: float
    faithfulness: float
    refusal_accuracy: float
    answerable_answer_rate: float
    answerable_accuracy: float
    gold_citation_recall: float
    evaluated: int
    unanswerable: int


def evaluate(chunks_path: Path, eval_path: Path, top_k: int = 5, pipeline: RAGPipeline | None = None) -> EvalMetrics:
    chunks = load_chunks(chunks_path)
    cases = json.loads(eval_path.read_text("utf-8"))
    pipeline = pipeline or RAGPipeline(chunks)
    precision_values: list[float] = []
    recall_values: list[float] = []
    citation_hits = citation_total = 0
    entailed = verdict_total = 0
    refusal_hits = refusal_total = 0
    answerable_total = answerable_answered = answerable_correct = 0
    gold_hits = gold_total = 0
    for case in cases:
        expected = set(case.get("expected_citations", []))
        release = case.get("release")
        from .retrieval import RetrievalFilters
        _, retrieved = pipeline.retriever.search(case["question"], RetrievalFilters(release=release), top_k=top_k)
        retrieved_citations = {item.chunk.citation for item in retrieved}
        if expected:
            hits = len(expected & retrieved_citations)
            precision_values.append(hits / max(len(retrieved_citations), 1))
            recall_values.append(hits / len(expected))
        answer = pipeline.answer(case["question"], release=release)
        if case["answerable"]:
            answerable_total += 1
            answerable_answered += int(not answer.refused)
            # Citation accuracy asks whether the cited clause supports its claim;
            # retrieval recall separately measures whether the gold clause was found.
            cited_verdicts = [verdict for verdict in answer.verdicts if verdict.citations]
            citation_hits += sum(int(verdict.entailed) for verdict in cited_verdicts)
            citation_total += max(len(cited_verdicts), 1)
            answer_citations = {citation for verdict in answer.verdicts if verdict.entailed for citation in verdict.citations}
            gold_hits += len(expected & answer_citations)
            gold_total += len(expected)
            answerable_correct += int(not answer.refused and bool(expected) and expected.issubset(answer_citations))
        else:
            refusal_total += 1
            refusal_hits += int(answer.refused)
        entailed += sum(int(v.entailed) for v in answer.verdicts)
        verdict_total += max(len(answer.verdicts), 1) if case["answerable"] else len(answer.verdicts)
    return EvalMetrics(
        sum(precision_values) / max(len(precision_values), 1),
        sum(recall_values) / max(len(recall_values), 1),
        citation_hits / max(citation_total, 1),
        entailed / max(verdict_total, 1),
        refusal_hits / max(refusal_total, 1),
        answerable_answered / max(answerable_total, 1),
        answerable_correct / max(answerable_total, 1),
        gold_hits / max(gold_total, 1),
        len(cases), refusal_total,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate grounded 3GPP retrieval and answering")
    parser.add_argument("chunks", type=Path)
    parser.add_argument("eval_set", type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--check-acceptance", action="store_true")
    parser.add_argument("--require-audited", action="store_true")
    parser.add_argument("--index-db", type=Path)
    parser.add_argument("--dense-model")
    parser.add_argument("--reranker-model")
    parser.add_argument("--nli-model")
    args = parser.parse_args()
    pipeline = None
    if any((args.index_db, args.dense_model, args.reranker_model, args.nli_model)):
        if not all((args.index_db, args.dense_model, args.reranker_model, args.nli_model)):
            parser.error("production evaluation requires index, dense, reranker, and NLI models together")
        from .providers import SentenceTransformerEmbedder, SentenceTransformerNLIJudge, SentenceTransformerReranker
        from .storage import SQLiteBM25Index, SQLiteDenseIndex
        from .verification import GroundednessVerifier
        chunks = load_chunks(args.chunks)
        embedder = SentenceTransformerEmbedder(args.dense_model)
        pipeline = RAGPipeline(
            chunks, embedder=embedder, reranker=SentenceTransformerReranker(args.reranker_model),
            verifier=GroundednessVerifier(SentenceTransformerNLIJudge(args.nli_model)),
            dense_index=SQLiteDenseIndex(args.index_db, chunks, embedder),
            sparse_index=SQLiteBM25Index(args.index_db, chunks),
        )
    metrics = evaluate(args.chunks, args.eval_set, args.top_k, pipeline)
    print(json.dumps(asdict(metrics), indent=2))
    if args.check_acceptance and (
        metrics.faithfulness < 0.90
        or metrics.citation_accuracy < 0.95
        or metrics.refusal_accuracy < 0.90
        or metrics.answerable_accuracy < 0.80
        or metrics.retrieval_recall_at_k < 0.80
        or metrics.gold_citation_recall < 0.80
    ):
        raise SystemExit(1)
    if args.require_audited:
        cases = json.loads(args.eval_set.read_text("utf-8"))
        errors = validate_provenance(cases, args.chunks, require_audited=True)
        if errors:
            print(json.dumps({"audit_errors": errors}, indent=2))
            raise SystemExit(1)


if __name__ == "__main__":
    main()
