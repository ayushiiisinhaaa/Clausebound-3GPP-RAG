import json
import tempfile
import unittest
from pathlib import Path

from rag3gpp.audit import create_candidates, validate_provenance
from rag3gpp.models import Chunk


class AuditTests(unittest.TestCase):
    def test_genuine_candidates_are_provenance_locked_and_pending(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); chunks_path = root / "chunks.jsonl"; eval_path = root / "eval.json"
            chunks = [Chunk(str(i), f"This is genuine evidence paragraph number {i} with enough source text to qualify for evaluation labeling and review.", "23.501", "Architecture", 18, "18.1.0", f"5.{i}", f"Topic {i}", None, source_sha256="source-hash") for i in range(2)]
            chunks_path.write_text("\n".join(json.dumps(c.to_dict()) for c in chunks), "utf-8")
            cases = create_candidates(chunks_path, eval_path, answerable_count=2)
            self.assertEqual(cases[0]["audit"]["status"], "pending")
            self.assertEqual(validate_provenance(cases, chunks_path), [])
            self.assertTrue(validate_provenance(cases, chunks_path, require_audited=True))

    def test_candidates_are_distributed_across_available_specs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); chunks_path = root / "chunks.jsonl"; eval_path = root / "eval.json"
            chunks = []
            for spec in ("23.501", "38.331"):
                for index in range(2):
                    chunks.append(Chunk(f"{spec}-{index}", "A genuine normative evidence paragraph with sufficient detail for a human-reviewed evaluation case.", spec, "Specification", 18, "18.1.0", f"5.{index}", f"Reviewed topic {index}", None, source_sha256="hash"))
            chunks_path.write_text("\n".join(json.dumps(chunk.to_dict()) for chunk in chunks), "utf-8")
            cases = create_candidates(chunks_path, eval_path, answerable_count=4)
            citations = [case["expected_citations"][0] for case in cases if case["answerable"]]
            self.assertEqual(sum("23.501" in citation for citation in citations), 2)
            self.assertEqual(sum("38.331" in citation for citation in citations), 2)

    def test_candidates_exclude_notes_and_choose_normative_clause_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); chunks_path = root / "chunks.jsonl"; eval_path = root / "eval.json"
            chunks = [
                Chunk("note", "NOTE: This incidental note is long enough to otherwise look like an eligible evaluation paragraph for selection.", "23.501", "Specification", 18, "18.1.0", "5.1", "Registration requirements", None, source_sha256="hash"),
                Chunk("normative", "The UE shall send the Registration Request to initiate the registration procedure under the specified conditions.", "23.501", "Specification", 18, "18.1.0", "5.1", "Registration requirements", None, source_sha256="hash"),
            ]
            chunks_path.write_text("\n".join(json.dumps(chunk.to_dict()) for chunk in chunks), "utf-8")
            cases = create_candidates(chunks_path, eval_path, answerable_count=1)
            self.assertEqual(cases[0]["evidence_excerpt"], chunks[1].text)


if __name__ == "__main__":
    unittest.main()
