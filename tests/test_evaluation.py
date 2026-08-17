import json
import unittest
from pathlib import Path

from rag3gpp.evaluation import evaluate
from rag3gpp.models import Answer


ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    def test_labeled_set_has_required_size_and_unanswerables(self):
        cases = json.loads((ROOT / "data/eval_set.json").read_text("utf-8"))
        self.assertGreaterEqual(len(cases), 50)
        self.assertLessEqual(len(cases), 100)
        self.assertGreaterEqual(sum(not c["answerable"] for c in cases), 5)

    def test_harness_reports_all_metrics(self):
        metrics = evaluate(ROOT / "data/sample_chunks.jsonl", ROOT / "data/eval_set.json")
        self.assertEqual(metrics.evaluated, 50)
        self.assertGreaterEqual(metrics.faithfulness, 0.9)
        self.assertGreaterEqual(metrics.refusal_accuracy, 0.9)
        self.assertGreaterEqual(metrics.answerable_answer_rate, 0.0)

    def test_refusing_every_answerable_case_cannot_game_acceptance_metrics(self):
        class Retriever:
            def search(self, *args, **kwargs): return None, []
        class RefusingPipeline:
            retriever = Retriever()
            def answer(self, *args, **kwargs): return Answer("refused", True)
        metrics = evaluate(ROOT / "data/sample_chunks.jsonl", ROOT / "data/eval_set.json", pipeline=RefusingPipeline())
        self.assertEqual(metrics.answerable_answer_rate, 0.0)
        self.assertEqual(metrics.answerable_accuracy, 0.0)
        self.assertEqual(metrics.citation_accuracy, 0.0)
        self.assertEqual(metrics.faithfulness, 0.0)


if __name__ == "__main__":
    unittest.main()
