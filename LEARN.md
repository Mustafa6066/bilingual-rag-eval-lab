# Hands-on walkthrough for Mustafa

**Goal:** make this starter your own by understanding every metric and producing one original, independently reproducible change.

## 1. Reproduce the baseline (15–25 minutes)

- Run `python -m unittest discover -s tests -v`. All nine tests should pass.
- Run `python -m raglab --output scratch/reproduction`.
- Verify stable metrics with:
  ```bash
  python scripts/check_results.py results/summary.json scratch/reproduction/summary.json
  ```
- Open both result SVG files. Notice that lexical BM25 has no cross-language recall on this dataset, whereas the concept mapping creates shared bilingual features.

Explain: how does BM25 use term frequency, inverse document frequency and document length? Look at `raglab/retrieval.py` and manually work through one score. How does the alias map change an Arabic query?

## 2. Investigate errors (about 30 minutes)

Read case u01 and u02 in each cases JSONL:
- Why can a verbatim citation be both grounded and wrong?
- Why can concept expansion make the answer gate less conservative?
- Why is cross-language Recall@5 not the same as bilingual answer quality?

Use a script or notebook to count mistakes by route and question type. Keep a short `NOTES.md` explaining one retrieval failure and one answer-evidence failure.

## 3. Conduct a controlled threshold experiment (30–45 minutes)

Try `--minimum-score 4`, `6`, and `8` in separate scratch outputs. The checked-in default is 2. Compare:
- Recall@5 (should not change; the gate runs post-retrieval)
- exact answer + correct citation
- false-answer rate
- coverage

Create a table or curve from your actual results. Do **not** choose a “best” threshold on the final test data and report it as an unbiased improvement. Use a dev partition, then evaluate on a held-out topic set.

## 4. Make one original improvement (1–3 hours)

Pick **one**:
1. Add 5–10 independently written Egyptian Arabic paraphrases with gold source IDs and no edits to dictionary aliases; add route-slice tests. Label any synthetic text.
2. Add a coverage gate that penalizes unmatched content features rather than treating raw BM25 as sufficient evidence. Compare precision and abstention on held-out topics.
3. Implement a proper multilingual embedding retriever in a separate optional module. Use a documented model and its required dependencies, record the exact model revision and license, cache it locally, and retain the CPU-only baseline.

Write a regression test, make a small commit that describes the real change, and update the README with method, actual results and limitations. Do not manufacture contributions or edit metrics manually.

## 5. Interview prep

Be ready to explain (in your own words):
- What a parallel query pair is and how the four route slices help evaluate retrieval.
- Why high Recall@5 and genuine citations can still coexist with a poor answer.
- What's noisy or biased about a hand-designed concept dictionary.
- How you separated retrieval and answer metrics.
- What original change **you** made, why, how you verified it, and what you would do at production scale.

A strong honest portfolio summary after the work is done can name this project, the baseline methods, the tested change and the measured improvement on a held-out set. Avoid presenting the AI-assisted starter alone as wholly self-developed or as a merged third-party contribution.
