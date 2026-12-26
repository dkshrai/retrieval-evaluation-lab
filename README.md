# Retrieval Evaluation Lab

A reproducible Python + SQLite evaluation pipeline for a small fictional workplace-policy question-answering system. It separates **data ingestion**, **retrieval**, **answer selection/abstention**, and **offline evaluation**, with deliberately imperfect results that expose limitations.

Everything runs locally with Python 3.11+ and the standard library; no model API, internet connection, API keys, personal data, or real employer policies are required.

## Run

```bash
python -m unittest discover -s tests -v
python -m policybench
```

This creates `reports/policybench.sqlite` (ignored by Git), a detailed `reports/evaluation.json`, and a human-readable `reports/evaluation.md`. The committed baseline report is reproducible. To experiment:

```bash
python -m policybench --min-score 4 --min-coverage 0.6 --top-k 5 --out reports/strict.json
```

## Architecture

```text
Synthetic JSONL policy docs + labeled questions
            |
    Validate IDs / types / foreign keys / answer spans
            |
        SQLite tables
            |
  BM25 lexical retrieval -> score, coverage, margin
            |
  Abstain or extract approved source answer span
            |
  Compare against held-out question labels
            |
    JSON metrics + Markdown error report
```

- **Data quality:** 10 fictional policy documents, 18 annotated questions (13 answerable; 5 unanswerable). Reject duplicate IDs, broken references, invalid labels, malformed JSON, or answer spans absent from source text. Validate before replacing data; rollback failed writes.
- **Retrieval:** tokenize and normalize; BM25 ranks candidates using inverse document frequency and length normalization. Tie-break by stable document ID. The baseline uses only document text, not question labels.
- **Answering:** if top match meets minimum score, query-token coverage and top-two score margin, return its stored reference span and source ID. Otherwise abstain. This is an extractive baseline, not an LLM or trained semantic RAG implementation.
- **Evaluation:** exact-match and grounded exact-match, recall@k, refusal accuracy, false refusal rate, coverage, selective accuracy and overall accuracy. Report per-category and per-question evidence. Metrics with zero denominators return null.
- **CI:** GitHub Actions configuration tests Python 3.11 and 3.12 and exercises the command-line pipeline. Local execution does not prove hosted CI ran.

### Baseline results (local run)

| Metric | Result | Counts |
|---|---:|---|
| Answer exact-match | 84.6% | 11 / 13 |
| Grounded exact-match | 84.6% | 11 / 13 |
| Retrieval recall@3 | 92.3% | 12 / 13 |
| Refusal accuracy | 80.0% | 4 / 5 |
| Coverage | 66.7% | 12 / 18 |
| Selective accuracy | 91.7% | 11 / 12 |
| Overall accuracy | 83.3% | 15 / 18 |

See [generated report](reports/evaluation.md) for configuration and failed cases, and [JSON](reports/evaluation.json) for full results.

### Trade-offs and limitations

These are **synthetic benchmark metrics**, not measurements on an employer's documents or claims of deployment. Question labels are only used in evaluation; the approved answer spans are part of the corpus. Thresholds are illustrative rather than calibrated to a disjoint validation set. BM25 does not understand semantic paraphrases, and a high-score result cannot reliably detect questions that are about a known policy topic but ask for unsupported facts. The benchmark intentionally measures and displays those failures rather than hiding them.

Useful future experiments include a separate dev/test split, semantic retrieval with reproducible embeddings, answer entailment verification, confidence calibration, source versioning, a FastAPI service, and privacy-preserving evaluation on appropriately permissioned documents.

## Repository layout

- `data/`: original synthetic fictional documents and question-reference pairs
- `policybench/ingest.py`: validation and transactional data loading
- `policybench/retrieval.py`: BM25 ranking and abstention
- `policybench/evaluate.py`: scoring and diagnostics
- `policybench/__main__.py`: CLI and report generation
- `tests/`: unit and integration tests
- `reports/`: baseline evaluation

## Walkthrough / interview practice

1. Trace how `load_database` validates foreign keys, then rebuilds both tables in one transaction.
2. Explain how BM25 favors informative rare tokens, controls long-document bias, and handles ties.
3. Contrast recall@3 (retrieval) with grounded exact-match (final answer), and why abstention helps only if calibrated well.
4. Re-run with stricter thresholds. Compare refusal accuracy versus answer coverage; inspect the false-refusal and near-domain examples rather than optimizing an aggregate number in isolation.
5. Explain what the baseline cannot prove: genuine LLM performance, real-data generalization, production privacy guarantees, or calibrated reliability.

This project is a local educational portfolio prototype. Review and reproduce the tests before presenting or discussing the implementation.
