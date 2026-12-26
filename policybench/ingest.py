"""Validate JSONL fixtures and load them atomically into SQLite."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path


class DataValidationError(ValueError):
    """Raised when the source data violates the benchmark contract."""


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    answer TEXT NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS questions (
    question_id TEXT PRIMARY KEY,
    query TEXT NOT NULL,
    expected_doc TEXT REFERENCES documents(doc_id),
    expected_answer TEXT,
    answerable INTEGER NOT NULL CHECK (answerable IN (0, 1)),
    category TEXT NOT NULL,
    CHECK (
      (answerable = 1 AND expected_doc IS NOT NULL AND expected_answer IS NOT NULL)
      OR (answerable = 0 AND expected_doc IS NULL AND expected_answer IS NULL)
    )
);
"""


def read_jsonl(path: Path) -> list[dict]:
    records = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as e:
            raise DataValidationError(f"{path.name}:{i}: invalid JSON: {e.msg}") from e
        if not isinstance(item, dict):
            raise DataValidationError(f"{path.name}:{i}: expected JSON object")
        records.append(item)
    if not records:
        raise DataValidationError(f"{path.name}: no records")
    return records


def _nonempty_fields(item: dict, keys: tuple[str, ...], label: str) -> None:
    for key in keys:
        if not isinstance(item.get(key), str) or not item[key].strip():
            raise DataValidationError(f"{label}: {key} must be a nonempty string")


def _unique(records: list[dict], key: str) -> None:
    seen = set()
    for record in records:
        value = record[key]
        if value in seen:
            raise DataValidationError(f"duplicate {key}: {value}")
        seen.add(value)


def validate(documents: list[dict], questions: list[dict]) -> dict:
    for d in documents:
        _nonempty_fields(d, ("doc_id", "title", "category", "answer", "text"), "document")
        if d["answer"] not in d["text"]:
            raise DataValidationError(f"{d['doc_id']}: answer must exist in source text")
    _unique(documents, "doc_id")
    index = {d["doc_id"]: d for d in documents}
    for q in questions:
        _nonempty_fields(q, ("question_id", "query", "category"), "question")
        qid = q["question_id"]
        if type(q.get("answerable")) is not bool:
            raise DataValidationError(f"{qid}: answerable must be a JSON boolean")
        if q["answerable"]:
            _nonempty_fields(q, ("expected_doc", "expected_answer"), qid)
            if q["expected_doc"] not in index:
                raise DataValidationError(f"{qid}: unknown expected_doc")
            if q["expected_answer"] != index[q["expected_doc"]]["answer"]:
                raise DataValidationError(f"{qid}: reference answer does not match document")
        elif q.get("expected_doc") is not None or q.get("expected_answer") is not None:
            raise DataValidationError(f"{qid}: unanswerable questions must have null labels")
    _unique(questions, "question_id")
    answerable = sum(q["answerable"] for q in questions)
    return {
        "document_count": len(documents),
        "question_count": len(questions),
        "answerable_count": answerable,
        "unanswerable_count": len(questions) - answerable,
        "duplicate_document_ids": 0,
        "duplicate_question_ids": 0,
        "orphan_gold_references": 0,
        "invalid_answer_spans": 0,
    }


def load_database(con: sqlite3.Connection, docs_path: Path, questions_path: Path) -> dict:
    documents, questions = read_jsonl(docs_path), read_jsonl(questions_path)
    quality = validate(documents, questions)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    with con:
        con.execute("DELETE FROM questions")
        con.execute("DELETE FROM documents")
        con.executemany(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
            [(d["doc_id"], d["title"], d["category"], d["answer"], d["text"]) for d in documents],
        )
        con.executemany(
            "INSERT INTO questions VALUES (?, ?, ?, ?, ?, ?)",
            [(q["question_id"], q["query"], q.get("expected_doc"), q.get("expected_answer"),
              int(q["answerable"]), q["category"]) for q in questions],
        )
    return quality
