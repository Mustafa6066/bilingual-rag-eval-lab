"""Passage retrieval: plain BM25 and dictionary-based cross-lingual BM25."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
import unicodedata

_AR_MARKS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06edـ]")
_AR_REPLACE = str.maketrans("أإآٱىؤئ", "اااايوي")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = set("""
the a an is are be been may must can could should of for to at in on by and or
with from as it its this that i my how what when which who where does do did
each every about only not no have has had after before more than without
في من الى على عن مع او و ثم هل ما ماذا متى كيف اين الذي التي ان
هذا هذه كل اي كم يجب يمكن ماذا عند بعد قبل دون
""".split())


def tokenize(text: str) -> list[str]:
    """Casefold, normalize Arabic spelling/marks, and remove fixed stopwords."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _AR_MARKS.sub("", text).translate(_AR_REPLACE)
    return [word for word in _WORD.findall(text) if word not in _STOP]


@dataclass(frozen=True)
class Passage:
    passage_id: str
    text: str
    language: str
    doc_id: str
    topic: str


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float
    matched_features: int


class FeatureMap:
    """Shared lexical concepts. This is not a learned embedding model."""

    def __init__(self, concepts: dict[str, list[str]] | None = None):
        self.aliases: dict[str, set[str]] = {}
        for concept, aliases in (concepts or {}).items():
            for alias in aliases:
                for word in tokenize(alias):
                    self.aliases.setdefault(word, set()).add(":" + concept.casefold())

    def __call__(self, text: str) -> list[str]:
        # Keep original features for monolingual matches, add shared concept IDs.
        tokens = tokenize(text)
        return [feature for token in tokens for feature in
                [token, *sorted(self.aliases.get(token, ()))]]



class BM25:
    """BM25 with positive IDF and stable tie-breaking, indexed per language."""

    def __init__(self, passages: list[Passage], feature_map: FeatureMap,
                 k1: float = 1.2, b: float = 0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be positive and b must be within [0, 1]")
        self.passages = tuple(passages)
        self.feature_map = feature_map
        self.k1, self.b = k1, b
        self.tf = [Counter(feature_map(p.text)) for p in passages]
        self.lengths = [sum(tf.values()) for tf in self.tf]
        self.avgdl = sum(self.lengths) / max(len(self.lengths), 1) or 1
        self.df = Counter(term for tf in self.tf for term in tf)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if k < 1:
            raise ValueError("k must be at least one")
        words = set(self.feature_map(query))
        hits = []
        n = len(self.passages)
        for p, tf, length in zip(self.passages, self.tf, self.lengths):
            matched = words & tf.keys()
            score = 0.0
            for word in sorted(matched):
                freq, df = tf[word], self.df[word]
                idf = math.log1p((n - df + 0.5) / (df + 0.5))
                score += idf * freq * (self.k1 + 1) / (
                    freq + self.k1 * (1 - self.b + self.b * length / self.avgdl))
            if score > 0:
                hits.append(Hit(p, score, len(matched)))
        return sorted(hits, key=lambda hit: (-hit.score, hit.passage.passage_id))[:k]


@dataclass(frozen=True)
class Answer:
    """A verbatim quote and its source ID, or an explicit abstention."""

    text: str | None
    citation: str | None
    reason: str


def extractive_answer(hits: list[Hit], *, minimum_features: int = 2,
                      minimum_score: float = 2.0) -> Answer:
    """A deliberately simple fixed abstention gate; does not call an LLM."""
    if not hits:
        return Answer(None, None, "no matching evidence")
    best = hits[0]
    if best.matched_features < minimum_features or best.score < minimum_score:
        return Answer(None, None, "below evidence threshold")
    return Answer(best.passage.text, best.passage.passage_id, "verbatim evidence")
