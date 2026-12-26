"""Offline labeled benchmark; metric denominators are explicit."""
from __future__ import annotations
import sqlite3
from dataclasses import asdict
from .retrieval import Document, Retriever


def ratio(n: int, d: int) -> float | None:
    return round(n / d, 6) if d else None


def score(con: sqlite3.Connection, *, min_score: float = 3.0,
          min_coverage: float = 0.4, min_margin: float = 0.3,
          top_k: int = 3) -> dict:
    documents = [Document(*row) for row in con.execute(
        "SELECT doc_id, title, category, answer, text FROM documents ORDER BY doc_id"
    )]
    search = Retriever(documents)
    cases = []
    for qid, query, expected_doc, expected_answer, answerable, category in con.execute(
        "SELECT question_id, query, expected_doc, expected_answer, answerable, category "
        "FROM questions ORDER BY question_id"
    ):
        p = search.predict(query, min_score, min_coverage, min_margin, top_k)
        correct = (p.answer == expected_answer and p.source_doc == expected_doc) if answerable else p.abstained
        cases.append({
            "question_id": qid, "query": query, "category": category,
            "answerable": bool(answerable), "expected_doc": expected_doc,
            "expected_answer": expected_answer, **asdict(p),
            "hits": [dict(doc_id=h.doc_id, score=round(h.score, 6), coverage=round(h.coverage, 6))
                     for h in p.hits],
            "correct": correct,
            "retrieved_gold": (expected_doc in [h.doc_id for h in p.hits]) if answerable else None,
            "answer_exact": (p.answer == expected_answer) if answerable else None,
        })
    a = [c for c in cases if c["answerable"]]
    u = [c for c in cases if not c["answerable"]]
    answered = [c for c in cases if not c["abstained"]]
    by_category = {}
    for c in cases:
        cat = by_category.setdefault(c["category"], {"count": 0, "correct": 0})
        cat["count"] += 1
        cat["correct"] += c["correct"]
    for cat in by_category.values():
        cat["accuracy"] = ratio(cat["correct"], cat["count"])
    return {
        "configuration": dict(min_score=min_score, min_coverage=min_coverage,
                              min_margin=min_margin, top_k=top_k),
        "metrics": {
            "answer_exact_match": ratio(sum(c["answer_exact"] for c in a), len(a)),
            "grounded_exact_match": ratio(sum(c["correct"] for c in a), len(a)),
            f"retrieval_recall_at_{top_k}": ratio(sum(c["retrieved_gold"] for c in a), len(a)),
            "refusal_accuracy": ratio(sum(c["abstained"] for c in u), len(u)),
            "false_refusal_rate": ratio(sum(c["abstained"] for c in a), len(a)),
            "coverage": ratio(len(answered), len(cases)),
            "selective_accuracy": ratio(sum(c["correct"] for c in answered), len(answered)),
            "overall_accuracy": ratio(sum(c["correct"] for c in cases), len(cases)),
        },
        "counts": {"answerable": len(a), "unanswerable": len(u),
                   "answered": len(answered), "total": len(cases)},
        "by_category": by_category,
        "cases": cases,
    }
