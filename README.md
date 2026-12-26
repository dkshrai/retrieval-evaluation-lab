# Retrieval Evaluation Lab

A small experiment in answering questions using fictional workplace policies. The aim is to measure both whether the system retrieves the right document and whether it should answer at all.

## Run

Python 3.11+; standard library only. No external API or private data.

```sh
python -m unittest discover -s tests -v
python -m policybench
```

The command validates the JSONL data, loads a local SQLite database, evaluates the question set and generates a [Markdown report](reports/evaluation.md) plus [JSON results](reports/evaluation.json).

To compare the effect of stricter thresholds, run:

```sh
python -m policybench --min-score 4 --min-coverage 0.6 --top-k 5 --out reports/strict.json
```

## Baseline results

10 fictional documents and 18 labeled questions (13 answerable, 5 unanswerable).

| Metric | Result |
| --- | ---: |
| Answer exact match | 11/13 (84.6%) |
| Retrieval recall@3 | 12/13 (92.3%) |
| Correct refusal | 4/5 (80.0%) |
| Answer coverage | 12/18 (66.7%) |
| Overall accuracy | 15/18 (83.3%) |

Three mistakes matter more than the aggregate score: one paraphrase and one lexical-gap question were refused; a near-domain unanswerable question was incorrectly answered. The full report identifies each case.

## Implementation

- [ingest.py](policybench/ingest.py) validates IDs, foreign keys, labels and source spans before updating SQLite transactionally.
- [retrieval.py](policybench/retrieval.py) scores document text using BM25 and checks score, token coverage and the gap between the two highest scores. It either returns a stored source span or abstains.
- [evaluate.py](policybench/evaluate.py) separates retrieval recall, exact-match accuracy, refusal and coverage metrics.

The CI workflow runs tests and the offline pipeline on Python 3.11 and 3.12. All 16 local tests and the initial hosted CI run passed.

## Next experiments

This is a synthetic, deterministic extractive baseline, not a production system or a trained LLM. The thresholds have not been calibrated against a separate validation set. Lexical scoring misses some paraphrases and cannot prove that an answer is supported simply because a document shares words with a question.

A separate development/test split and a semantic retrieval baseline would make the next comparison more meaningful.
