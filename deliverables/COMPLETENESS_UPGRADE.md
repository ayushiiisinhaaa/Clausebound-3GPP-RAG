# Grounded completeness upgrade

## Implemented

1. Specification-aware release resolution prevents a global latest release from being mislabeled as the latest release of a filtered specification.
2. Deterministic facets extend beyond architecture:
   - definitions: exact official term;
   - lists: identifiers/items and their functions/relationships;
   - procedures: initiation, sequence/messages, and completion/outcome.
3. Explicit cross-specification and end-to-end questions retain evidence from multiple specifications and fail closed unless the final verified claims cite at least two specifications. End-to-end procedures must also contain verified initiation, progression, and terminal outcome evidence.
4. Broad architecture answers must contain multiple independently verified aspects and at least one supported topology/interface statement.
5. Multi-row DOCX tables become row-level evidence chunks with the table header repeated as retrieval context. The extractive generator omits the header from the answer.
6. Health output now exposes documents, element-type counts, the coverage matrix, and missing release pairs.
7. Retrieval scores are bounded to `[0, 1]`, calibrated per intent, and strengthened by clause-family coverage instead of accepting an isolated semantic match.
8. Broad procedure context is scope-filtered and stage-aware. Generic registration questions require explicit UE initiation and an actual accepted/completed outcome; unrequested handover, emergency, abnormal, access-specific, and re-allocation evidence is excluded.
9. The UI distinguishes unique cited clauses from supporting evidence passages, so repeated chunks from one clause are no longer mislabeled as multiple sources. Refused responses strip discarded candidate claims at the API boundary and the UI independently ignores them.

## Verification

- 102 automated tests passed, plus 16 parameterized edge cases.
- Python compilation passed.
- The 50-case synthetic acceptance harness passed:
  - retrieval recall@5: 1.0;
  - citation accuracy: 1.0;
  - faithfulness: 1.0;
  - refusal accuracy: 1.0;
  - answerable answer rate: 0.825;
  - answerable accuracy: 0.8;
  - gold-citation recall: 0.95.
- The staged official corpus contains 168,147 unique chunks across 27 version-pinned documents, including 79,543 row-level table chunks, with no duplicate IDs or missing required provenance fields.

## Activation boundary

The active BGE index remains paired with corpus/3gpp/chunks.jsonl. The table-aware corpus is staged as corpus/3gpp/chunks.upgraded.jsonl; it must not replace the active corpus until a matching persistent index completes:

    uv run rag3gpp-index corpus\3gpp\chunks.upgraded.jsonl corpus\3gpp\index.upgraded.bge.sqlite3 --dense-model BAAI/bge-small-en-v1.5

The builder is resumable. After completion, start the service with the upgraded corpus, its upgraded glossary, and the upgraded index. Production validation will reject an incomplete or mismatched pairing.

## Intentionally external

- Independent human approval of the real 50-case benchmark cannot be automated by the implementation.
- Natural-language synthesis requires an authorized LLM provider; its output remains subject to the existing claim-level verifier.
- TS 23.501 Figures 4.2.3-1 and 4.2.3-2 now have provenance-locked topology transcriptions and a matching incrementally extended index. Other diagram-only semantics still require the same extraction, checksum, transcription, and audit process; captions alone cannot pass as complete architecture evidence.
- Additional official specifications must be acquired, version-pinned, hashed, ingested, indexed, and audited before they can expand supported knowledge.
