import unittest

from rag3gpp.providers import SentenceTransformerEmbedder, SentenceTransformerNLIJudge


class FakeConfig:
    id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}


class FakeModelWrapper:
    config = FakeConfig()


class FakeCrossEncoder:
    model = FakeModelWrapper()
    def __init__(self, logits): self.logits = logits
    def predict(self, pairs, show_progress_bar=False): return [self.logits]


class ProviderTests(unittest.TestCase):
    def test_embedder_uses_explicit_inference_batch_size(self):
        class Values(list):
            def tolist(self): return list(self)
        class FakeEmbedModel:
            def encode(self, texts, **kwargs):
                self.kwargs = kwargs
                return Values([[1.0]])
        embedder = object.__new__(SentenceTransformerEmbedder)
        embedder.inference_batch_size = 64
        embedder.model = FakeEmbedModel()
        self.assertEqual(embedder.embed(["evidence"]), [[1.0]])
        self.assertEqual(embedder.model.kwargs["batch_size"], 64)

    def test_three_way_nli_uses_entailment_label(self):
        judge = object.__new__(SentenceTransformerNLIJudge)
        judge.model_name_or_path = "fake"; judge.threshold = 0.8; judge.device = None
        judge.model = FakeCrossEncoder([-4.0, 5.0, -2.0])
        entailed, score, _ = judge.entails("claim", "evidence")
        self.assertTrue(entailed)
        self.assertGreater(score, 0.99)


if __name__ == "__main__":
    unittest.main()
