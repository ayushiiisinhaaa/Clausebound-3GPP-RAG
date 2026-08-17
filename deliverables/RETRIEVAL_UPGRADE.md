# Retrieval upgrade: external review and independent implementation

## Repositories inspected

- `EpisodeYu/3GPP-Everything` (AGPL-3.0 in GitHub metadata): hybrid RRF, multi-query/HyDE, per-facet map-reduce reranking, round-robin facet merge, self-RAG retry, and small-to-big evaluation.
- `saria-lh/3GPP-RAG-chat` (MIT): a simple BGE + Chroma + LlamaIndex vector-only local pipeline.
- `nabeegh-khan/3gpp-rag` (no detected repository license): fixed-size overlapping chunks, Chroma similarity top-k, GPT generation, and RAGAS evaluation.
- `netop-team/TeleQnA`: telecom benchmark data, not a retrieval implementation.
- `vibrantlabsai/ragas` (Apache-2.0): general RAG evaluation framework.

No source code was copied. The selected ideas were reimplemented independently to preserve this project's interfaces and avoid importing AGPL or unlicensed code.

## Selected design

1. Broad architecture queries are separated from explicit variants.
2. Deterministic facets cover overview, network functions/planes, and reference points/interfaces without requiring an LLM.
3. Every facet performs dense + BM25 retrieval and RRF fusion.
4. A bounded candidate pool is cross-encoder reranked for each facet.
5. Facet rankings are merged round-robin so one exact-phrase facet cannot crowd out the others.
6. A global rerank preserves overall relevance and the existing confidence contract.
7. Broad architecture context anchors on the strongest base clause, then performs bounded small-to-big sibling expansion.
8. Notes and unrequested variants are excluded from broad answers, while explicit variant questions remain eligible.
9. Descriptive figure evidence supersedes duplicate bare captions.
10. Existing release/spec filters, scenario contradictions, source IDs, NLI verification, and fail-closed refusal logic remain unchanged.

## Verified behavior

- `what is Non-roaming architecture` returns TS 23.501 clause 4.2.3 base Figures 4.2.3-1 and 4.2.3-2 plus the Control Plane interface statement.
- It excludes concurrent access, NEF, interworking, I-SMF insertion, and NOTE text.
- An explicit concurrent-access/single-PDU question still retrieves Figure 4.2.3-4.
- Different-PLMN architecture still returns two separate AMFs and excludes single-AMF evidence.
- RRCSetupRequest, 5G System definition, and irrelevant-question refusal behavior remain correct.
- 85 tests and 16 parameterized subtests pass.

The persistent corpus and vector index did not require rebuilding because the upgrade changes query-time planning, ranking, and context selection only; chunk IDs and embeddings are unchanged.
