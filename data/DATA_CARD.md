# Dataset card: synthetic bilingual facility policies

**Origin:** AI-assisted, original invented community-facility policies and bilingual question pairs. These do not describe actual locations, organizations, customers or operational rules; no external source corpus or private data is used.

**Composition:** 20 topics (e.g., library, museum, bus, kitchen); each topic has two parallel sentence passages in English and Arabic. That is 40 language-specific documents and 80 passages. There are 40 answerable pairs (one question pair per policy) and 10 in-domain unanswerable pairs. Both languages query both source languages, for 200 evaluation cases per retrieval method.

**Schema**
- Corpus: `doc_id`, `topic`, `language`, `passages[{passage_id,text}]`
- Questions: `pair_id`, `answerable`, `topic`, `questions{en,ar}`, `gold_passages{en,ar}`, `gold_answers{en,ar}`
- Answerable gold labels reference exact sentence-level evidence; negatives have empty gold fields. Loading validates unique IDs, matching source language and gold answer text.
- Concept dictionary: manually authored bilingual term aliases for common domain concepts. It is an illustrative feature map, not a translation dataset or model.

**Intended use:** CPU-only introduction to measuring cross-lingual retrieval, citation selection and abstention. Labels are supplied as exact pairs by construction; no independent human annotation was performed. The intended next step is bilingual human review of translation fidelity, then an independent held-out challenge set.

**Not suitable for:** policy advice, production-quality evaluation, multilingual leaderboard claims, or training a learned model. Concept dictionary and data share vocabulary and topic design. The benchmark is too small to generalize and does not adequately represent dialects or morphology. The gate measures overlap and score rather than semantic entailment.

**Licensing:** owner should choose an explicit software/data license before downstream reuse. All entries are synthetic; no rights in third-party sources are asserted or required for the benchmark itself.
