# Clausebound: grounded 3GPP RAG

Clausebound is a fail-closed, release-aware retrieval and verification pipeline for 3GPP TS/TR documents. The language model is an optional last-mile component; retrieval, citations, verification, and refusal decisions remain separate and testable.

The files under `data/sample_*` are a synthetic smoke-test corpus. The official-corpus workflow downloads version-pinned documents directly from 3GPP and records their URLs and SHA-256 checksums; generated specification files and indexes are intentionally excluded from source control.

## Architecture and contracts

```text
DOCX ingestion → clause chunks → dense + BM25 indexes
  → query plan → RRF hybrid retrieval → cross-encoder rerank
  → parent-aware context → citation-forced generation
  → claim entailment verification → confidence gate
  → cited answer or explicit refusal
```

| Stage | Module | Input → output contract |
|---|---|---|
| Ingestion | `rag3gpp.ingestion` | Folder of `.docx` + metadata manifest → ordered structured elements |
| Chunking | `rag3gpp.ingestion.chunk_elements` | Elements + document metadata + glossary → clause-aligned `Chunk` records |
| Dense/sparse indexes | `rag3gpp.indexing` | Same chunk list → independently queryable dense and BM25 rankings |
| Query understanding | `rag3gpp.query` | User text → expanded query, release/spec filters, inspectable subqueries |
| Fusion/rerank | `rag3gpp.retrieval` | Query plan → RRF-fused `RetrievalResult` records with all scores |
| Context | `rag3gpp.context` | Ranked results → deduplicated, parent-expanded tagged source blocks |
| Generation | `rag3gpp.generation` | Query + source blocks → citation-bearing draft or `INSUFFICIENT_GROUNDING` |
| Verification | `rag3gpp.verification` | Draft + exact source blocks → per-claim entailment verdicts and stripped text |
| Gate | `rag3gpp.gating` | Retrieval scores + verdict coverage → allow or refuse decision |
| API/UI | `rag3gpp.api` | JSON chat request → verified `Answer`; citations open exact source text |

The offline baseline uses deterministic hashing, BM25, lexical reranking, extractive generation, and conservative lexical entailment so tests run without a network or model credentials. The `rag3gpp.providers` module supplies concrete sentence-transformers dense/cross-encoder adapters and a Transformers NLI judge for production. All adapters implement the same narrow interfaces.

Broad architecture questions use deterministic overview/component/interface facets. Definition, list, and procedure questions receive their own deterministic facets for exact terms, item relationships, initiation, sequence, and completion. Each facet retrieves dense and BM25 candidates, reranks a bounded pool independently, and contributes results through a round-robin merge. Final scores are bounded and calibrated by intent, while clause-family support favors coherent evidence over a single high-scoring leaf. The context stage anchors broad architecture on the strongest base clause and expands only compatible siblings. Explicitly requested variants remain eligible; unrequested variants, notes, interworking cases, and redundant figure captions are excluded from broad answers.

Latest-release resolution is specification-aware: selecting a specification without a release uses the newest release actually present for that specification, not the corpus-wide maximum. Questions that explicitly request cross-specification or end-to-end evidence preserve multiple specifications in the context and refuse unless the verified answer cites at least two specifications. Broad procedures reject unrequested emergency, handover, abnormal-case, access-specific, and re-allocation branches and require verified initiation and outcome stages. Broad architecture answers require multiple supported aspects and topology/interface evidence; caption-only diagram evidence is refused.

The active localhost configuration also loads `corpus/3gpp/diagram_chunks.jsonl`, a checksum-locked transcription of TS 23.501 Figures 4.2.3-1 and 4.2.3-2, with `index.diagrams.bge.sqlite3`. The extended index was created from the validated base index and embeds only the two sidecar records; the base corpus and index remain unchanged. Figure relationship IDs, embedded paths, and EMF checksums are recorded in `diagram_chunks.provenance.json`.

## Quick start

Python 3.11+ is required. With `uv`:

```powershell
cd C:\path\to\chatbox
uv sync
uv run python -m unittest discover -v
uv run rag3gpp-serve --chunks data/sample_chunks.jsonl
```

Open `http://127.0.0.1:8080`. The service has no runtime dependency in offline mode.
Run these commands from the repository directory containing `pyproject.toml`. If `uv run rag3gpp-serve` reports `program not found`, the usual cause is running it from the home directory instead of this project directory; `uv run python -m rag3gpp.api --chunks data/sample_chunks.jsonl` is an equivalent module entry point.

## Ingest real specifications

Acquire version-pinned documents directly from the official 3GPP archive. The validated core workflow uses six specifications across Releases 15-18, plus NGAP across Releases 16-18:

```powershell
uv run rag3gpp-fetch corpus\3gpp --spec 23.501 --spec 23.502 --spec 24.501 --spec 29.518 --spec 33.501 --spec 38.331
uv run rag3gpp-fetch corpus\3gpp --spec 38.413 --release 16 --release 17 --release 18
uv run rag3gpp-ingest corpus\3gpp\documents corpus\3gpp\chunks.jsonl --manifest corpus\3gpp\manifest.json
```

`rag3gpp-fetch` supports TS 23.501, 23.502, 24.501, 29.518, 33.501, 38.331, and 38.413. Fetches are resumable and incremental batches merge into the manifest. The official latest Release 15 TS 38.413 archive contains a legacy `.doc` file, while this ingestion path deliberately accepts DOCX only; that combination fails explicitly and is not advertised as available. Releases 16-18 of TS 38.413 are supported.

Create a metadata manifest. Release is deliberately mandatory because inferring it from a 3GPP filename can silently mislabel evidence.

```json
{
  "23501-h20.docx": {
    "spec_number": "23.501",
    "spec_title": "System architecture for the 5G System",
    "release": 17,
    "version": "17.2.0",
    "publication_date": "2021-06",
    "working_group": "SA2"
  }
}
```

Then ingest:

```powershell
uv run rag3gpp-ingest C:\specs C:\indexes\chunks.jsonl --manifest C:\specs\manifest.json
```

The command also writes `chunks.glossary.json` and `chunks.documents.json`. When a manifest is provided it is the authoritative document list; stale files and paths outside the source root are not ingested. The parser verifies the version printed inside each document against the manifest and extracts the publication month from the document front matter. Adjacent prose/code is coalesced into bounded same-clause evidence chunks, while definitions, abbreviations, tables, and figures remain distinct. Multi-row tables are split into independently retrievable rows with repeated header context; the header is not returned alone as an answer. Retrieval children link to parent clauses, and every record carries filterable release/spec/version plus archive URL and source checksum metadata. Acronym expansion is document-local; only mappings that agree across documents are exported for query expansion.

## Production model mode

Install the optional stack, cache the approved models, and build the crash-resumable production index:

```powershell
uv sync --extra models
$env:HF_HOME="$PWD\.models"
uv run rag3gpp-index corpus\3gpp\chunks.jsonl corpus\3gpp\index.bge.sqlite3 --dense-model BAAI/bge-small-en-v1.5
```

The index stores its schema version, corpus fingerprint, embedding-model identity, BM25 postings, dense vectors, and committed progress. Interrupted builds resume at the last completed chunk; incomplete or model-mismatched indexes refuse to serve.

The verified local stack uses:

- `BAAI/bge-small-en-v1.5` for retrieval-tuned embeddings;
- `cross-encoder/ms-marco-MiniLM-L6-v2` for candidate reranking;
- `cross-encoder/nli-deberta-v3-small` for three-way entailment verification.

Configure grounded LLM generation and API access, then start strict production mode:

```powershell
$env:HF_HOME="$PWD\.models"
$env:HF_HUB_OFFLINE="1"
$env:OPENAI_API_KEY="..."
$env:RAG3GPP_LLM_MODEL="gpt-5.6-luna"
$env:RAG3GPP_SERVICE_TOKEN="replace-with-a-long-random-token"
uv run rag3gpp-serve --production
```

Production mode refuses startup unless the persistent index, all three local models, an LLM model, its credential, and a service access token are configured. The LLM call uses the Responses API, temperature `0`, the citation-forcing prompt, and no tools; its draft remains untrusted until the independent NLI verifier accepts each cited claim. The model ID is configuration, not hard-coded policy.

To use an LLM for wording, inject an implementation of `TextGenerator` into `GroundedGenerator`. It receives the locked citation-forcing prompt and temperature cannot exceed `0.2`. Its output still passes through the independent verifier and gate. There is no parametric fallback path.

## Evaluation

The bundled set contains 50 labeled questions, including 10 deliberately unanswerable cases:

```powershell
uv run rag3gpp-eval data/sample_chunks.jsonl data/eval_set.json --check-acceptance
```

The command reports retrieval precision/recall@5, citation accuracy, claim faithfulness, refusal accuracy, answerable answer rate/accuracy, and gold-citation recall. `--check-acceptance` fails below 90% faithfulness, 95% citation accuracy, 90% refusal accuracy, 80% answerable accuracy, 80% retrieval recall, or 80% gold-citation recall. An answerable refusal contributes a failure instead of disappearing from citation and faithfulness denominators.

Current synthetic fixture result:

```json
{
  "retrieval_precision_at_k": 0.2644444444444444,
  "retrieval_recall_at_k": 1.0,
  "citation_accuracy": 1.0,
  "faithfulness": 1.0,
  "refusal_accuracy": 1.0,
  "answerable_answer_rate": 0.825,
  "answerable_accuracy": 0.8,
  "gold_citation_recall": 0.95,
  "evaluated": 50,
  "unanswerable": 10
}
```

Precision@5 is low because the smoke corpus has only ten chunks and the harness asks for one gold clause per question. This is not a production benchmark. The acceptance claims must be re-established on real Release 15–18 material, including human review of a citation sample.

Create a 50-case provenance-locked set from genuine clauses and perform the required human review:

```powershell
uv run rag3gpp-audit create corpus\3gpp\chunks.jsonl data\eval_3gpp_real.json
uv run rag3gpp-audit review data\eval_3gpp_real.json corpus\3gpp\chunks.jsonl --auditor "Your Name"
uv run rag3gpp-audit validate data\eval_3gpp_real.json corpus\3gpp\chunks.jsonl --require-audited
```

Each answerable label contains a verbatim evidence paragraph and source-document checksum. Acceptance refuses to certify pending, rejected, modified, or checksum-mismatched labels. Run the real-model harness after approval:

```powershell
uv run rag3gpp-eval corpus\3gpp\chunks.jsonl data\eval_3gpp_real.json `
  --index-db corpus\3gpp\index.bge.sqlite3 `
  --dense-model BAAI/bge-small-en-v1.5 `
  --reranker-model cross-encoder/ms-marco-MiniLM-L6-v2 `
  --nli-model cross-encoder/nli-deberta-v3-small `
  --check-acceptance --require-audited
```

## HTTP interface

`POST /api/chat`:

```json
{"query":"Which message starts RRC connection establishment?","release":18,"spec_number":"38.331"}
```

Every successful answer has at least one source; refusals set `refused: true` and explain the failed gate. `GET /api/source/{chunk_id}` returns the exact indexed clause element used by the clickable source panel.

`GET /api/health` is available to deployment probes and reports document count, element-type counts, the exact spec/release matrix, and missing matrix pairs. When `RAG3GPP_SERVICE_TOKEN` is configured, chat and source endpoints require `Authorization: Bearer <token>`. Responses carry request IDs, CSP, frame-denial, referrer, and MIME-sniffing protections. The service enforces configurable per-client rate limits and emits structured JSON operational events without logging question text.

Container deployment files are included:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

The container runs as an unprivileged user with a read-only filesystem; the pinned model cache and generated corpus/index are mounted read-only.

## Operational safeguards

- Keep raw specifications and model artifacts immutable and record their checksums alongside an index build.
- Calibrate rerank and NLI thresholds per release and question class; do not lower them to improve answer rate.
- Log query plans, filters, chunk IDs, scores, raw drafts, verdicts, and final decisions without logging restricted user content.
- Treat a model timeout, missing index, malformed citation, unavailable verifier, or version ambiguity as a refusal—not permission to bypass a stage.
- Re-run ingestion and the full labeled harness for each corpus/model/configuration revision.
