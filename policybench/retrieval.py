"""Small BM25 retriever and abstaining extractive QA baseline."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

STOP = frozenset(
    "a an the is are to of and or in on at by from for with as how what when where "
    "can could should do does did it i my you your we our me be have has which any "
    "much many there if this that up".split()
)


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.casefold()) if w not in STOP]


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    category: str
    answer: str
    text: str


@dataclass(frozen=True)
class Hit:
    doc_id: str
    score: float
    coverage: float


@dataclass(frozen=True)
class Prediction:
    answer: str | None
    source_doc: str | None
    abstained: bool
    reason: str
    hits: tuple[Hit, ...]


class Retriever:
    """IDF-weighted, length-normalized retrieval over document text."""

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        if not documents:
            raise ValueError("retrieval corpus must not be empty")
        if not math.isfinite(k1) or k1 < 0:
            raise ValueError("k1 must be finite and nonnegative")
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be finite and between 0 and 1")
        self.documents = {d.doc_id: d for d in documents}
        if len(self.documents) != len(documents):
            raise ValueError("retrieval corpus must have unique document IDs")
        self.k1, self.b = k1, b
        self.freq = {d.doc_id: Counter(tokens(d.title + " " + d.text)) for d in documents}
        self.length = {doc_id: sum(freq.values()) for doc_id, freq in self.freq.items()}
        self.avg_len = max(sum(self.length.values()) / len(documents), 1.0)
        counts = Counter(t for freq in self.freq.values() for t in freq)
        n = len(documents)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5))
                    for t, df in counts.items()}

    def rank(self, query: str) -> list[Hit]:
        qtokens = set(tokens(query))
        if not qtokens:
            return []
        hits = []
        for doc_id, freq in self.freq.items():
            common = qtokens.intersection(freq)
            if not common:
                continue
            factor = self.k1 * (1 - self.b + self.b * self.length[doc_id] / self.avg_len)
            score = sum(self.idf[t] * freq[t] * (self.k1 + 1) / (freq[t] + factor)
                        for t in sorted(common))
            hits.append(Hit(doc_id, score, len(common) / len(qtokens)))
        return sorted(hits, key=lambda h: (-h.score, h.doc_id))

    def predict(self, query: str, min_score: float = 3.0,
                min_coverage: float = 0.4, min_margin: float = 0.3,
                top_k: int = 3) -> Prediction:
        if top_k < 1 or min_score < 0 or not 0 <= min_coverage <= 1 or min_margin < 0:
            raise ValueError("invalid retrieval thresholds")
        ranked = self.rank(query)
        hits = tuple(ranked[:top_k])
        if not ranked:
            return Prediction(None, None, True, "no lexical evidence", hits)
        best = ranked[0]
        if best.score < min_score or best.coverage < min_coverage:
            return Prediction(None, None, True, "insufficient lexical evidence", hits)
        if len(ranked) > 1 and best.score - ranked[1].score < min_margin:
            return Prediction(None, None, True, "ambiguous retrieval", hits)
        return Prediction(self.documents[best.doc_id].answer, best.doc_id, False,
                          "source answer span returned", hits)
