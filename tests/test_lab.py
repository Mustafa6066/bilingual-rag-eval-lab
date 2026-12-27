"""Run via stdlib unittest or pytest. No network dependencies."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from raglab.evaluation import load_benchmark, ratio, run, score_rows
from raglab.retrieval import BM25, FeatureMap, Passage, extractive_answer, tokenize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


class RetrievalTests(unittest.TestCase):
    def test_arabic_normalization(self):
        self.assertEqual(tokenize("أَخْبَار، إِجَازَة"), ["اخبار", "اجازة"])
        self.assertEqual(tokenize("THE Library!"), ["library"])

    def test_crosslingual_concept(self):
        ar = Passage("x-ar-1", "تفتح المكتبة صباحا", "ar", "x-ar", "library")
        idx = BM25([ar], FeatureMap({"library": ["library", "المكتبة"],
                                    "opening": ["open", "تفتح"]}))
        self.assertEqual(idx.search("library open")[0].passage.passage_id, "x-ar-1")
        self.assertEqual(BM25([ar], FeatureMap()).search("library open"), [])

    def test_deterministic_order_and_no_zero_score_hits(self):
        p1 = Passage("a", "apples are fruit", "en", "a", "fruit")
        p2 = Passage("b", "apples are fruit", "en", "b", "fruit")
        idx = BM25([p2, p1], FeatureMap())
        self.assertEqual([p.passage.passage_id for p in idx.search("apples")], ["a", "b"])
        self.assertEqual(idx.search("airplane"), [])
        with self.assertRaises(ValueError):
            idx.search("apples", k=0)

    def test_abstention_and_verbatim_evidence(self):
        p = Passage("a", "The library opens early.", "en", "a", "library")
        idx = BM25([p], FeatureMap())
        self.assertIsNone(extractive_answer([]).citation)
        self.assertIsNone(extractive_answer(idx.search("library")).text)
        result = extractive_answer(idx.search("library opens"),
                                  minimum_score=0.0)
        self.assertEqual(result.text, p.text)
        self.assertEqual(result.citation, p.passage_id)


class BenchmarkTests(unittest.TestCase):
    def test_corpus_cardinality_and_ground_truth(self):
        passages, questions, concepts = load_benchmark(DATA)
        self.assertEqual(len(passages), 80)
        self.assertEqual(len(questions), 50)
        self.assertEqual(sum(q["answerable"] for q in questions), 40)
        self.assertEqual(len({p.doc_id for p in passages}), 40)
        self.assertTrue(concepts)

    def test_metric_denominators_and_abstention(self):
        row = {"answerable": False, "abstained": True, "gold_rank": None,
               "citation_correct": False, "citation_grounded": False,
               "answer_exact": False, "latency_ms": 0.1}
        m = score_rows([row])
        self.assertIsNone(m["recall_at_5"])
        self.assertIsNone(m["citation_accuracy_given_answer"])
        self.assertEqual(m["abstention_recall"], 1)
        self.assertEqual(m["false_answer_rate"], 0)
        self.assertIsNone(ratio(0, 0))

    def test_all_routes_and_citations(self):
        result = run(DATA)
        self.assertEqual(set(result["models"]), {"bm25", "concept_bm25"})
        for model in result["models"].values():
            self.assertEqual(model["overall"]["cases"], 200)
            self.assertEqual(model["overall"]["answerable"], 160)
            self.assertEqual(model["overall"]["unanswerable"], 40)
            self.assertEqual(len(model["rows"]), 200)
            self.assertEqual(model["overall"]["verbatim_grounding_given_answer"], 1)
            for route in ("en->en", "en->ar", "ar->en", "ar->ar"):
                self.assertEqual(model["by_route"][route]["cases"], 50)
        plain, concepts = result["models"]["bm25"], result["models"]["concept_bm25"]
        self.assertGreater(concepts["by_route"]["en->ar"]["recall_at_5"],
                           plain["by_route"]["en->ar"]["recall_at_5"])

    def test_threshold_changes_coverage_not_retrieval(self):
        low = run(DATA, methods=("concept_bm25",), minimum_score=0)
        high = run(DATA, methods=("concept_bm25",), minimum_score=1000)
        a = low["models"]["concept_bm25"]["overall"]
        b = high["models"]["concept_bm25"]["overall"]
        self.assertEqual(a["recall_at_5"], b["recall_at_5"])
        self.assertGreater(a["answer_coverage"], b["answer_coverage"])
        self.assertEqual(b["false_answer_rate"], 0)

    def test_cli_outputs_are_complete(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            subprocess.run([sys.executable, "-m", "raglab", "--data", str(DATA),
                            "--output", str(out)], cwd=ROOT, check=True,
                           capture_output=True, text=True)
            data = json.loads((out / "summary.json").read_text())
            self.assertEqual(data["pair_count"], 50)
            for method in ("bm25", "concept_bm25"):
                lines = (out / f"{method}_cases.jsonl").read_text().splitlines()
                self.assertEqual(len(lines), 200)
                self.assertTrue(all(json.loads(line)["pair_id"] for line in lines))
            self.assertIn("Recall@5", (out / "comparison.svg").read_text())


if __name__ == "__main__":
    unittest.main()
