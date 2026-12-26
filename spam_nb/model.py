"""Multinomial Naive Bayes, written out instead of imported.

score(class) = log P(class) + sum over tokens of log P(token | class)

Laplace smoothing gives unseen tokens a small probability, and working with
logarithms avoids underflow on long messages.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

LABELS = ("ham", "spam")
# Replacing concrete values by their type generalises: every phone number is the same evidence.
PATTERNS = (
    (re.compile(r"(?:https?://|www\.)\S+", re.I), " _url_ "),
    (re.compile(r"[£$€]\s?\d[\d,.]*"), " _money_ "),
    (re.compile(r"\b\d{5,}\b"), " _number_ "),
    (re.compile(r"\b\d+\b"), " _digits_ "),
)
TOKEN = re.compile(r"_[a-z]+_|[a-z']{2,}|!")


def tokenize(text: str) -> list[str]:
    for pattern, replacement in PATTERNS:
        text = pattern.sub(replacement, text)
    words = TOKEN.findall(text.lower())
    return words + [f"{a} {b}" for a, b in zip(words, words[1:], strict=False)]


class NaiveBayes:
    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.documents: Counter[str] = Counter()
        self.tokens: dict[str, Counter[str]] = {label: Counter() for label in LABELS}
        self.vocabulary: set[str] = set()
        self.totals: dict[str, int] = {}

    def fit(self, samples: Iterable[tuple[str, str]]) -> NaiveBayes:
        for label, text in samples:
            self.documents[label] += 1
            self.tokens[label].update(tokenize(text))
        if any(self.documents[label] == 0 for label in LABELS):
            raise ValueError("training data must contain both classes")
        self._finish()
        return self

    def _finish(self) -> None:
        self.vocabulary = set().union(*self.tokens.values())
        self.totals = {label: sum(self.tokens[label].values()) for label in LABELS}

    def _log_likelihood(self, token: str, label: str) -> float:
        count = self.tokens[label][token]
        return math.log((count + self.alpha) / (self.totals[label] + self.alpha * len(self.vocabulary)))

    def token_weight(self, token: str) -> float:
        """Log-likelihood ratio. Positive values point to spam."""
        return self._log_likelihood(token, "spam") - self._log_likelihood(token, "ham")

    def spam_probability(self, text: str) -> float:
        log_odds = math.log(self.documents["spam"] / self.documents["ham"])
        log_odds += sum(self.token_weight(t) for t in tokenize(text) if t in self.vocabulary)
        return 1 / (1 + math.exp(-max(min(log_odds, 700), -700)))

    def explain(self, text: str, top: int = 5) -> list[tuple[str, float]]:
        known = {t for t in tokenize(text) if t in self.vocabulary}
        return sorted(((t, self.token_weight(t)) for t in known), key=lambda x: -abs(x[1]))[:top]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"alpha": self.alpha, "documents": self.documents,
                                    "tokens": self.tokens}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> NaiveBayes:
        data = json.loads(path.read_text(encoding="utf-8"))
        model = cls(data["alpha"])
        model.documents = Counter(data["documents"])
        model.tokens = {label: Counter(data["tokens"][label]) for label in LABELS}
        model._finish()
        return model
