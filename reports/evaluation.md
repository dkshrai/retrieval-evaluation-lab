# PolicyBench evaluation report

Synthetic fictional policy corpus; deterministic BM25 + extractive answer baseline.

## Data quality

| Check | Value |
|---|---:|
| document_count | 10 |
| question_count | 18 |
| answerable_count | 13 |
| unanswerable_count | 5 |
| duplicate_document_ids | 0 |
| duplicate_question_ids | 0 |
| orphan_gold_references | 0 |
| invalid_answer_spans | 0 |

## Configuration

| Parameter | Value |
|---|---:|
| min_score | 3.0 |
| min_coverage | 0.4 |
| min_margin | 0.3 |
| top_k | 3 |

## Metrics

| Metric | Value |
|---|---:|
| answer_exact_match | 84.6% |
| grounded_exact_match | 84.6% |
| retrieval_recall_at_3 | 92.3% |
| refusal_accuracy | 80.0% |
| false_refusal_rate | 15.4% |
| coverage | 66.7% |
| selective_accuracy | 91.7% |
| overall_accuracy | 83.3% |

## Error analysis

| Question | Category | Expected | Actual | Reason |
|---|---|---|---|---|
| Q12 | paraphrase | P08 | refusal | insufficient lexical evidence |
| Q13 | lexical-gap | P01 | refusal | no lexical evidence |
| Q18 | near-domain-unanswerable | refusal | P03 | source answer span returned |

## Interpretation

Lexical retrieval can fail on paraphrases and can incorrectly accept a question that mentions the right topic but requests information absent from the document. This is an illustrative synthetic benchmark, not a production safety guarantee.
