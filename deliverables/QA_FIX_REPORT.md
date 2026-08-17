# Clausebound QA remediation report

## Implemented and verified

- Strict API validation rejects non-object JSON, non-string/null queries, bool/float releases, invalid specs, unsupported spec/release pairs, filter/question conflicts, and queries over 2,000 characters.
- Public chat/source responses omit local paths, archive URLs, checksums, internal scores, diagnostics, and verifier verdicts.
- Requests are rate-limited and bounded by a model concurrency semaphore; excess work receives HTTP 503 instead of queuing without limit.
- Definition intent supports common variants, contractions, Unicode punctuation, short aliases, and qualified forms without misrouting procedures or architectures.
- Comparisons are detected before list/architecture intent, retain evidence across releases, and must cite every named release.
- Scenario constraints normalize Unicode/spaced hyphens; generic words such as source/target are not treated as scenario constraints.
- Retrieval uses pinned BGE embeddings, BM25 fusion, a real cross-encoder reranker, and a final cross-encoder answer-relevance check.
- Broad architecture retrieval now uses deterministic query facets, bounded per-facet hybrid reranking, fair round-robin merging, and hierarchical base-clause expansion. Unrequested variants and notes cannot consume the context budget.
- Final retrieval confidence is bounded to `[0, 1]`, uses intent-specific thresholds, and incorporates clause-family facet coverage.
- Definition, list, and procedure queries now use deterministic exact-term, item/function, initiation, sequence, and completion facets.
- A specification filter with no release now resolves to the newest release available for that specification rather than the global corpus maximum.
- Explicit cross-specification and end-to-end questions reserve evidence from multiple specifications and refuse unless the verified answer cites at least two specifications.
- End-to-end procedure answers additionally require verified initiation, progression, and terminal outcome evidence; incomplete flows and procedure-detail boilerplate are refused.
- Generic procedure answers use scope-filtered context and stage-aware selection. Registration answers must explicitly show UE initiation and an accepted/completed outcome; unrequested emergency, handover, abnormal-case, access-specific, and AMF re-allocation branches are excluded.
- Broad architecture answers require multiple verified aspects plus supported topology/interface detail.
- Multi-row tables are ingested as row-level evidence with repeated header context; headers are retrieval-only context and cannot become standalone answers.
- Health reporting exposes document count, element-type counts, and missing spec/release matrix pairs.
- Architecture ranking uses generic topology/interface/function cues, preserves adjacent scenario/consequence statements, and rejects wireline substitutions for trusted Non-3GPP questions.
- Initiator-message questions return the requesting/initiating message only; neighbouring reject/complete catalogue entries are excluded.
- The final relevance gate rejects factual answers that omit an entire requested multi-term concept, even when a model gives a high score to another phrase in the question.
- Every attached citation must independently entail its claim. Lowercase clause suffixes are accepted, front matter/references are ineligible, and exact supporting chunk IDs are retained.
- Every verified claim exposes its inspectable source IDs. Multi-item answers retain all evidence chunks and the UI opens the correct source per claim with HTTP error handling.
- The response and UI report unique cited clauses separately from evidence-passage count, preventing multiple passages under one citation from appearing as multiple sources.
- Refused responses cannot expose internally verified-but-incomplete candidate claims: the API clears claims and sources, while the UI renders refusal text only.
- Document glossary expansion is release/document-local. Only consensus acronym mappings are exported for query expansion.
- Ingestion uses an authoritative, path-safe manifest; excludes front matter/history; preserves definitions/tables/figures/reference rows; and coalesces adjacent prose/code into bounded clause chunks.
- The persistent index is fingerprinted, model-pinned, resumable, explicitly rebuildable, and globally length-bucketed. Dense search is vectorized with NumPy and BM25 lengths are cached.
- Evaluation now penalizes answerable refusals and reports answerable answer rate/accuracy plus gold-citation recall. Acceptance includes retrieval and answer correctness thresholds.
- Real audit candidates are provenance-locked, distributed across specifications, exclude notes/generic headings, prefer normative evidence, and remain pending until a human approves them.
- The UI shows baseline/local-model/production mode accurately, displays exact corpus coverage, validates spec syntax, and mirrors the API query limit.

## Corpus coverage

- TS 23.501, 23.502, 24.501, 29.518, 33.501, and 38.331: Releases 15-18.
- TS 38.413 (NGAP): Releases 16-18.
- Total: 27 official version-pinned documents with archive provenance and SHA-256 checksums, producing 96,239 clean clause chunks.

## External actions still required for a production claim

- TS 38.413 Release 15 is distributed by 3GPP as legacy `.doc`; a trusted local DOC-to-DOCX converter is not installed. Acquisition fails explicitly rather than silently omitting or misparsing it.
- `data/eval_3gpp_real.json` is deliberately marked `pending`; an independent human must review/approve labels before `--require-audited` can pass.
- Fully credentialed `--production` mode requires an LLM model/API credential and service access token. No credentials were supplied, so localhost is run in transparent `local-models` mode with extractive generation rather than pretending production LLM availability.

## Automated verification

- 102 tests passed, plus 16 parameterized edge cases.
- Python compilation and JavaScript syntax checks passed.
- Synthetic evaluation: retrieval recall 1.0, citation accuracy 1.0, faithfulness 1.0, refusal accuracy 1.0, answerable answer rate 0.825, answerable accuracy 0.8, and gold-citation recall 0.95.
- A side-by-side table-aware corpus was generated and validated at corpus/3gpp/chunks.upgraded.jsonl: 168,147 unique chunks, 79,543 table chunks, 27 provenance-complete documents, no duplicate IDs, and no missing required fields. It is deliberately not activated until its model-pinned dense/BM25 index is completed.
- Live localhost acceptance passed for RRCSetupRequest selection, the different-PLMN/two-AMF architecture, irrelevant-question refusal, malformed payloads, unsupported coverage pairs, and public-source privacy.
- Live retrieval acceptance passed for the 5G System definition, the complete TS 23.501 non-3GPP reference-point list, and the broad non-roaming architecture. The architecture answer is grounded in checksum-locked transcriptions of official Figures 4.2.3-1/2 and covers N1/N2/N3/N4/N6, the UE-(R)AN-UPF-DN path, and principal control-plane reference points without duplicate claims.
- Browser automation CLI was unavailable in this environment; HTTP end-to-end checks exercised the same live UI API and source endpoints.
