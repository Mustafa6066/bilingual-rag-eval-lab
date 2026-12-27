"""Measure retrieval quality separately from evidence selection and abstention."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from .retrieval import BM25, FeatureMap, Passage, extractive_answer

LANGUAGES = ("en", "ar")
K = 5


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_benchmark(data: Path) -> tuple[list[Passage], list[dict], dict]:
    passages: list[Passage] = []
    for doc in read_jsonl(data / "corpus.jsonl"):
        for p in doc["passages"]:
            passages.append(Passage(p["passage_id"], p["text"], doc["language"],
                                    doc["doc_id"], doc["topic"]))
    questions = read_jsonl(data / "questions.jsonl")
    concepts = json.loads((data / "concepts.json").read_text(encoding="utf-8"))
    lookup = {p.passage_id: p for p in passages}
    if len(lookup) != len(passages):
        raise ValueError("duplicate passage IDs")
    question_ids = {q["pair_id"] for q in questions}
    if len(question_ids) != len(questions):
        raise ValueError("duplicate question pair IDs")
    for q in questions:
        if set(q["questions"]) != set(LANGUAGES):
            raise ValueError(f"missing question language: {q['pair_id']}")
        for lang in LANGUAGES:
            if q["answerable"]:
                gold = lookup[q["gold_passages"][lang]]
                if gold.language != lang or gold.text != q["gold_answers"][lang]:
                    raise ValueError(f"invalid ground truth: {q['pair_id']}")
            elif q["gold_passages"] or q["gold_answers"]:
                raise ValueError(f"unanswerable pair has gold evidence: {q['pair_id']}")
    return passages, questions, concepts


def ratio(numerator: float, denominator: int) -> float | None:
    """Undefined metrics are null rather than misleading zero."""
    return round(numerator / denominator, 6) if denominator else None


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile; p in (0, 1]."""
    if not values:
        return 0.0
    return sorted(values)[max(0, math.ceil(p * len(values)) - 1)]


def score_rows(rows: list[dict]) -> dict:
    positives = [r for r in rows if r["answerable"]]
    negatives = [r for r in rows if not r["answerable"]]
    answered = [r for r in rows if not r["abstained"]]
    correct = [r for r in positives if r["answer_exact"] and r["citation_correct"]]
    return {
        "cases": len(rows),
        "answerable": len(positives),
        "unanswerable": len(negatives),
        "recall_at_5": ratio(sum(r["gold_rank"] is not None for r in positives), len(positives)),
        "mrr_at_5": ratio(sum(1 / r["gold_rank"] for r in positives if r["gold_rank"]), len(positives)),
        "answer_exact_with_correct_citation": ratio(len(correct), len(positives)),
        "answer_coverage": ratio(len(answered), len(rows)),
        "citation_accuracy_given_answer": ratio(sum(r["citation_correct"] for r in answered), len(answered)),
        "verbatim_grounding_given_answer": ratio(sum(r["citation_grounded"] for r in answered), len(answered)),
        "abstention_recall": ratio(sum(r["abstained"] for r in negatives), len(negatives)),
        "false_answer_rate": ratio(sum(not r["abstained"] for r in negatives), len(negatives)),
        "median_ms": round(median([r["latency_ms"] for r in rows]), 6) if rows else None,
        "p95_ms": round(percentile([r["latency_ms"] for r in rows], .95), 6) if rows else None,
    }


def run(data: Path, *, methods: tuple[str, ...] = ("bm25", "concept_bm25"),
        minimum_features: int = 2, minimum_score: float = 2.0) -> dict:
    if minimum_features < 1 or not math.isfinite(minimum_score) or minimum_score < 0:
        raise ValueError("minimum_features must be >= 1 and minimum_score finite and nonnegative")
    passages, questions, concepts = load_benchmark(data)
    lookup = {p.passage_id: p for p in passages}
    output = dict(
        schema_version=1, pair_count=len(questions), passages=len(passages),
        documents=len({p.doc_id for p in passages}),
        notes="CPU-only. Synthetic benchmark; both variants use fixed evidence gates. "
              "Concept aliases were hand-written for these domains. No LLM, embeddings, or APIs.",
        settings={"k": K, "k1": 1.2, "b": 0.75, "minimum_features": minimum_features, "minimum_score": minimum_score,
                  "latency": "wall-clock retrieval+extractive gate, milliseconds; excludes index setup"},
        models={},
    )
    for method in methods:
        if method not in ("bm25", "concept_bm25"):
            raise ValueError(f"unknown method: {method}")
        features = FeatureMap(concepts if method == "concept_bm25" else None)
        indexes = {lang: BM25([p for p in passages if p.language == lang], features)
                   for lang in LANGUAGES}
        rows = []
        for q in questions:
            for query_language in LANGUAGES:
                for source_language in LANGUAGES:
                    start = perf_counter_ns()
                    hits = indexes[source_language].search(q["questions"][query_language], k=K)
                    answer = extractive_answer(hits, minimum_features=minimum_features,
                                              minimum_score=minimum_score)
                    elapsed = (perf_counter_ns() - start) / 1_000_000
                    gold_id = q["gold_passages"].get(source_language)
                    ids = [hit.passage.passage_id for hit in hits]
                    rank = ids.index(gold_id) + 1 if gold_id in ids else None
                    cited = lookup.get(answer.citation)
                    rows.append({
                        "pair_id": q["pair_id"], "query_language": query_language,
                        "source_language": source_language,
                        "answerable": q["answerable"], "gold_passage": gold_id,
                        "retrieved": ids, "gold_rank": rank, "abstained": answer.text is None,
                        "citation": answer.citation, "answer": answer.text, "decision": answer.reason,
                        "citation_correct": bool(gold_id and answer.citation == gold_id),
                        "citation_grounded": bool(cited and answer.text == cited.text),
                        "answer_exact": bool(q["answerable"] and answer.text == q["gold_answers"][source_language]),
                        "latency_ms": round(elapsed, 6),
                    })
        output["models"][method] = {
            "overall": score_rows(rows),
            "by_route": {f"{query_lang}->{source_lang}": score_rows(
                [r for r in rows if r["query_language"] == query_lang and r["source_language"] == source_lang])
                for query_lang in LANGUAGES for source_lang in LANGUAGES},
            "rows": rows,
        }
    return output
