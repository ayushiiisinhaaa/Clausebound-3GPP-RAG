from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .models import Chunk

MODEL_REVISIONS = {
    "BAAI/bge-small-en-v1.5": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "cross-encoder/ms-marco-MiniLM-L6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "cross-encoder/nli-deberta-v3-small": "fa2804872c3b4bd748f38c0185cc85775361e735",
}


@dataclass
class SentenceTransformerEmbedder:
    """Dense embedding adapter backed by a locally loaded sentence-transformers model."""
    model_name_or_path: str
    device: str | None = None
    revision: str | None = None
    inference_batch_size: int = 64

    @property
    def identity(self) -> str:
        suffix = f"@{self.revision}" if self.revision else ""
        return f"sentence-transformers:{self.model_name_or_path}{suffix}"

    def __post_init__(self) -> None:
        self.revision = self.revision or MODEL_REVISIONS.get(self.model_name_or_path)
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install the 'models' optional dependency") from exc
        self.model = SentenceTransformer(self.model_name_or_path, device=self.device, revision=self.revision)

    def embed(self, texts: list[str]) -> list[list[float]]:
        values = self.model.encode(
            texts,
            batch_size=self.inference_batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return values.tolist()


@dataclass
class SentenceTransformerReranker:
    """True query-document cross-encoder adapter."""
    model_name_or_path: str
    device: str | None = None
    revision: str | None = None

    def __post_init__(self) -> None:
        self.revision = self.revision or MODEL_REVISIONS.get(self.model_name_or_path)
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("Install the 'models' optional dependency") from exc
        self.model = CrossEncoder(self.model_name_or_path, device=self.device, revision=self.revision)

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        pairs = [(query, f"{chunk.section_title}\n{chunk.text}") for chunk in chunks]
        raw = self.model.predict(pairs, show_progress_bar=False)
        values = raw.tolist() if hasattr(raw, "tolist") else list(raw)
        # Cross-encoder scores are model-specific. Sigmoid maps logits to the gate's 0..1 contract.
        import math
        return [1.0 / (1.0 + math.exp(-float(value))) for value in values]


@dataclass
class TransformersNLIJudge:
    """Claim/evidence entailment adapter backed by a sequence-classification NLI model."""
    model_name_or_path: str
    threshold: float = 0.80
    device: int = -1

    def __post_init__(self) -> None:
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError("Install the 'models' optional dependency") from exc
        self.classifier = pipeline("text-classification", model=self.model_name_or_path, device=self.device, top_k=None)

    def entails(self, claim: str, evidence: str) -> tuple[bool, float, str]:
        raw: Any = self.classifier({"text": evidence, "text_pair": claim})
        labels = raw[0] if raw and isinstance(raw[0], list) else raw
        scores = {str(item["label"]).lower(): float(item["score"]) for item in labels}
        entailment = max((score for label, score in scores.items() if "entail" in label or label in {"label_2", "2"}), default=0.0)
        return entailment >= self.threshold, entailment, "NLI entailment probability"


@dataclass
class SentenceTransformerNLIJudge:
    """Three-way contradiction/entailment/neutral cross-encoder verifier."""
    model_name_or_path: str
    threshold: float = 0.80
    device: str | None = None
    revision: str | None = None

    def __post_init__(self) -> None:
        self.revision = self.revision or MODEL_REVISIONS.get(self.model_name_or_path)
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("Install the 'models' optional dependency") from exc
        self.model = CrossEncoder(self.model_name_or_path, device=self.device, revision=self.revision)

    def entails(self, claim: str, evidence: str) -> tuple[bool, float, str]:
        import math
        raw = self.model.predict([(evidence, claim)], show_progress_bar=False)
        logits = raw[0].tolist() if hasattr(raw[0], "tolist") else list(raw[0])
        maximum = max(float(value) for value in logits)
        probabilities = [math.exp(float(value) - maximum) for value in logits]
        total = sum(probabilities)
        probabilities = [value / total for value in probabilities]
        labels = getattr(self.model.model.config, "id2label", {})
        entailment_index = next((int(index) for index, label in labels.items() if "entail" in str(label).lower()), 1)
        score = probabilities[entailment_index]
        return score >= self.threshold, score, "three-way NLI entailment probability"
