"""SMS Spam Collection (Almeida and Hidalgo, UCI Machine Learning Repository, CC BY 4.0)."""

from __future__ import annotations

import random
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"

Sample = tuple[str, str]


def load(path: Path) -> list[Sample]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    samples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        label, _, text = line.partition("\t")
        if text:
            samples.append((label, text))
    # Spam campaigns repeat, and a message seen in training must not appear in the test set.
    return list(dict.fromkeys(samples))


def folds(samples: list[Sample], k: int = 5, seed: int = 42) -> list[tuple[list[Sample], list[Sample]]]:
    """Stratified k-fold split: each fold keeps the class ratio."""
    rng = random.Random(seed)
    buckets: list[list[Sample]] = [[] for _ in range(k)]
    for label in ("ham", "spam"):
        group = [s for s in samples if s[0] == label]
        rng.shuffle(group)
        for i, sample in enumerate(group):
            buckets[i % k].append(sample)
    return [([s for j, b in enumerate(buckets) if j != i for s in b], buckets[i]) for i in range(k)]
