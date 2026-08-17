from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-./][A-Za-z0-9]+)*")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in",
    "is", "of", "on", "or", "the", "to", "what", "when", "which", "with",
    "about", "across", "compare", "describe", "enumerate", "explain", "identify",
    "list", "please", "release", "releases", "tell",
}


def tokenize(text: str, drop_stopwords: bool = False) -> list[str]:
    tokens = [value.lower() for value in TOKEN_RE.findall(text)]
    return [t for t in tokens if t not in STOPWORDS] if drop_stopwords else tokens


def cosine(left: list[float], right: list[float]) -> float:
    denom = math.sqrt(sum(x * x for x in left)) * math.sqrt(sum(x * x for x in right))
    return sum(a * b for a, b in zip(left, right)) / denom if denom else 0.0


def lexical_entailment_score(claim: str, evidence: str) -> float:
    claim_tokens = tokenize(claim, drop_stopwords=True)
    evidence_tokens = Counter(tokenize(evidence, drop_stopwords=True))
    if not claim_tokens:
        return 0.0
    covered = sum(1 for token in claim_tokens if evidence_tokens[token])
    return covered / len(claim_tokens)
