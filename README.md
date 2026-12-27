# Bilingual RAG Evaluation Lab

**Arabic + English · Cross-lingual retrieval · Evidence-grounded answers · Reproducible CPU benchmark**

A small, dependency-free Python benchmark for a practical question: can a system retrieve the correct evidence across Arabic and English, and does it know when that evidence does **not** answer the question?

> **AI-assisted starter:** The initial dataset and implementation were prepared with AI assistance for Mustafa to learn from, independently verify, extend, and review. This is not a claim of original human-authored research, production deployment, or upstream open-source contribution.

![Measured Recall@5 in Arabic and English, comparing BM25 against dictionary-augmented BM25](results/comparison.svg)

## What is evaluated?

- **50 parallel question pairs** (50 English + 50 Arabic): 40 answerable and 10 unanswerable pairs.
- **80 passages** (40 parallel topic documents; two passages per language-specific document). All policies and facilities are invented.
- **Four routes:** English → English, Arabic → Arabic, English → Arabic, Arabic → English. Each method receives 200 cases: 160 answerable and 40 unanswerable.
- **Plain BM25** vs. **concept-augmented BM25**. The latter adds common bilingual concept IDs from a hand-authored dictionary to lexical features. It is a deterministic, domain-specific lexical baseline, **not** a neural embedding or translation model.

This experiment retrieves *source-language* evidence and returns an exact cited sentence using a fixed threshold; it does not generate a free-form answer with an LLM. Retrieval is measured separately from evidence selection and abstention.

## Quick start

Requires Python 3.10+ (locally exercised on Python 3.12). No API key, GPU, model download, database, or third-party runtime package.

```bash
python -m raglab
python -m unittest discover -s tests -v
```

The first command writes the summary, a chart, and every individual case to `results/`. To preserve the checked-in baseline during experiments, use a separate output directory:

```bash
python -m raglab --minimum-score 8 --output scratch/threshold-8
```

Optional, if pytest is already installed: `python -m pytest -q`. The included standard-library suite does not require pytest.

## Architecture

```mermaid
flowchart LR
  A["Parallel questions (EN/AR)"] --> B["Query tokenizer"]
  C["Synthetic corpus (EN/AR)"] --> D["Language-specific passage index"]
  E["Shared bilingual concept dictionary"] -. "concept variant" .-> B
  E -. "concept variant" .-> D
  B --> F["BM25 ranker"]
  D --> F
  F --> G["Top 5 evidence"]
  G --> H{"Evidence gate"}
  H -->|passes| I["Verbatim sentence + citation"]
  H -->|fails| J["Abstain"]
  G --> K["Retrieval metrics"]
  I --> L["Answer / citation metrics"]
  J --> L
  K --> M["JSON + SVG report"]
  L --> M
```

## Measured baseline

Actual output of `python -m raglab`; quality results were reproduced across fresh runs, while latency varies by host. No network calls or model inference are involved.

| Metric | Plain BM25 | Concept BM25 |
|:--|--:|--:|
| Recall@5 (answerable cases) | 50.0% | 100.0% |
| MRR@5 | 0.4719 | 0.9969 |
| Exact answer with correct citation (answerable cases) | 44.4% | 98.1% |
| Citation accuracy among answered cases | 78.0% | 86.3% |
| Grounding among answered cases (verbatim source match) | 100.0% | 100.0% |
| Abstention recall on unanswerable cases | 67.5% | 40.0% |
| False answer rate on unanswerable cases ↓ | 32.5% | 60.0% |
| Answer coverage across all cases | 45.5% | 91.0% |

Latency and exact per-route metrics are in [summary.json](results/summary.json). Individual records, ranked evidence IDs and error decisions are available in [plain BM25 cases](results/bm25_cases.jsonl) and [concept BM25 cases](results/concept_bm25_cases.jsonl).

**The main result is a trade-off, not a claim of model superiority.** Concept expansion recovered cross-language evidence on this hand-authored benchmark, but answering more cases also increased false answers. See case **u01, en → en**: “How much does a monthly library membership cost?” The concept retriever quotes a passage about opening hours. The quote is real, but irrelevant to the question. This illustrates why a literal citation alone is not proof of an accurate answer.

As a small exploratory diagnostic, raising the minimum BM25 score from 2 to 8 reduced the concept method’s false answer rate from 60% to 30%, while exact answer coverage on answerable cases fell from 98.125% to 86.875%. This uses the same benchmark; it is not an independently validated calibration. The checked-in baseline retains the original gate.

### Metric definitions

- **Recall@5:** fraction of answerable cases where the designated gold passage appears in the first five positive-score matches. There is one gold passage per case.
- **MRR@5:** mean reciprocal rank of the gold passage, with zero for a miss.
- **Exact answer with citation:** fraction of answerable cases where both returned sentence and citation exactly match the designated gold evidence, including abstentions as incorrect.
- **Citation accuracy:** correctly cited gold evidence among non-abstained cases; answers to unanswerable queries count as incorrect.
- **Verbatim grounding:** fraction of non-abstained cases whose returned text exactly matches the cited corpus passage. This is a mechanical check, not semantic entailment.
- **Abstention recall / false answer rate:** fractions of unanswerable cases receiving no answer / receiving an answer. They sum to 1.
- **Latency:** median and nearest-rank p95 wall-clock time for retrieval + evidence gate. Excludes indexing, file I/O and any external model.

## Repo map

| Path | Purpose |
|---|---|
| `data/corpus.jsonl` | Parallel synthetic passages and stable citation IDs |
| `data/questions.jsonl` | Parallel questions and per-source-language labels |
| `data/concepts.json` | Transparent bilingual concept dictionary |
| `raglab/retrieval.py` | Arabic normalization, feature mapping, BM25 and abstention |
| `raglab/evaluation.py` | Data validation, route-wise retrieval and answer metrics |
| `raglab/report.py` | Self-contained SVG generated from measured results |
| `tests/test_lab.py` | Unit, integration and CLI tests; stdlib/pytest-compatible |
| `scripts/check_results.py` | Compare stable metrics without machine-dependent latency |
| `.github/workflows/ci.yml` | Repeat the tests and compare benchmark metrics in CI |

## Limitations

The dataset is intentionally small, synthetic, and sentence-aligned. Both corpus and bilingual aliases were prepared for the same topic set, so the high concept recall is **in-domain and susceptible to benchmark leakage**, not a test of translation quality or broad Arabic retrieval. Scores and the gate are not calibrated probabilities. No generative LLM or learned embeddings are evaluated. Different retrieval methods' scores are not naturally comparable. Several questions share vocabulary with passages that do not answer them; source evidence alone does not establish correctness. There is no separate development/test partition yet.

A stronger study would add independent human-verified Egyptian Arabic and Modern Standard Arabic queries, unrelated distractor documents, held-out topic categories, and an actual multilingual embedding baseline. Optimize thresholds on development only, then report untouched held-out test metrics.

## Learn and extend

Follow [the hands-on checklist](LEARN.md). Before claiming a portfolio achievement, rerun this project independently, review the source, make an original tested change, and document exactly what you contributed. Do not place private company code, customer data, credentials, or proprietary policies in the public repository.

## Data and provenance

See [data/DATA_CARD.md](data/DATA_CARD.md) for synthetic-data origin, label structure, uses and limitations. No HPE, WaselAI, or customer data is included. The owner should choose a software/data license before representing this repository as openly licensed for reuse.
