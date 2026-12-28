import copy
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from policybench.ingest import DataValidationError, read_jsonl, validate, load_database
from policybench.retrieval import Document, Retriever, tokens
from policybench.evaluate import score, ratio

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data/documents.jsonl"
QUESTIONS = ROOT / "data/questions.jsonl"


class IngestTests(unittest.TestCase):
    def setUp(self):
        self.docs = read_jsonl(DOCS)
        self.questions = read_jsonl(QUESTIONS)

    def test_valid_fixture(self):
        report = validate(self.docs, self.questions)
        self.assertEqual(report["document_count"], 10)
        self.assertEqual(report["question_count"], 18)

    def test_duplicate_documents_rejected(self):
        with self.assertRaisesRegex(DataValidationError, "duplicate doc_id"):
            validate(self.docs + [self.docs[0]], self.questions)

    def test_duplicate_questions_rejected(self):
        with self.assertRaisesRegex(DataValidationError, "duplicate question_id"):
            validate(self.docs, self.questions + [self.questions[0]])

    def test_missing_gold_document_rejected(self):
        fixture = copy.deepcopy(self.questions)
        fixture[0]["expected_doc"] = "MISSING"
        with self.assertRaisesRegex(DataValidationError, "unknown expected_doc"):
            validate(self.docs, fixture)

    def test_nonexistent_answer_span_rejected(self):
        docs = copy.deepcopy(self.docs)
        docs[0]["answer"] = "Not within the source text."
        with self.assertRaisesRegex(DataValidationError, "answer must exist"):
            validate(docs, self.questions)

    def test_unanswerable_label_rejected(self):
        questions = copy.deepcopy(self.questions)
        questions[-1]["expected_doc"] = "P01"
        with self.assertRaisesRegex(DataValidationError, "null labels"):
            validate(self.docs, questions)

    def test_invalid_reload_preserves_valid_data(self):
        with sqlite3.connect(":memory:") as con, tempfile.TemporaryDirectory() as tmp:
            load_database(con, DOCS, QUESTIONS)
            broken = Path(tmp) / "docs.jsonl"
            broken.write_text("{malformed\n")
            with self.assertRaises(DataValidationError):
                load_database(con, broken, QUESTIONS)
            self.assertEqual(con.execute("SELECT count(*) FROM documents").fetchone()[0], 10)
            self.assertEqual(con.execute("PRAGMA foreign_key_check").fetchall(), [])


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.retriever = Retriever([Document(**d) for d in read_jsonl(DOCS)])

    def test_tokens_normalize(self):
        self.assertEqual(tokens("What is the IT-service desk?"), ["service", "desk"])

    def test_exact_lexical_retrieval(self):
        p = self.retriever.predict("What is the expense claim filing deadline?")
        self.assertFalse(p.abstained)
        self.assertEqual(p.source_doc, "P03")
        self.assertEqual(p.answer, "Submit expense claims within 30 calendar days of purchase.")

    def test_unknown_query_abstains(self):
        p = self.retriever.predict("Where are the penguins?")
        self.assertTrue(p.abstained)
        self.assertIsNone(p.answer)

    def test_determinism(self):
        self.assertEqual(self.retriever.rank("office attendance"), self.retriever.rank("office attendance"))

    def test_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            self.retriever.predict("anything", top_k=0)

    def test_close_scores_abstain(self):
        r = Retriever([Document("A","Alpha","test","Alpha answer","overlap keyword"),
                       Document("B","Beta","test","Beta answer","overlap keyword")])
        pred = r.predict("overlap keyword", min_score=0, min_coverage=0)
        self.assertTrue(pred.abstained)
        self.assertEqual(pred.reason, "ambiguous retrieval")
        self.assertEqual([h.doc_id for h in pred.hits], ["A", "B"])


class EvaluationTests(unittest.TestCase):
    def test_metrics_and_counts(self):
        with sqlite3.connect(":memory:") as con:
            load_database(con, DOCS, QUESTIONS)
            r = score(con)
        self.assertEqual(r["counts"], {"answerable": 13, "unanswerable": 5, "answered": 12, "total": 18})
        self.assertAlmostEqual(r["metrics"]["answer_exact_match"], 11 / 13, places=6)
        self.assertAlmostEqual(r["metrics"]["retrieval_recall_at_3"], 12 / 13, places=6)
        self.assertAlmostEqual(r["metrics"]["refusal_accuracy"], 4 / 5, places=6)
        self.assertAlmostEqual(r["metrics"]["overall_accuracy"], 15 / 18, places=6)
        self.assertEqual(sum(c["correct"] for c in r["cases"]), 15)

    def test_denominator_zero(self):
        self.assertIsNone(ratio(0, 0))

    def test_entrypoint_rejects_path_collisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            report = folder / "report.json"
            for extra in (["--out", str(folder / "report.md")],
                          ["--db", str(report), "--out", str(report)],
                          ["--docs", str(report), "--out", str(report)]):
                with self.subTest(extra=extra):
                    run = subprocess.run([sys.executable, "-m", "policybench",
                                          "--db", str(folder / "db.sqlite"), *extra],
                                         cwd=ROOT, capture_output=True, text=True)
                    self.assertEqual(run.returncode, 2)
                    self.assertIn("paths must be distinct", run.stderr)
                    self.assertFalse(any(folder.iterdir()))

    def test_entrypoint_rejects_nonfinite_thresholds(self):
        for option in ("--min-score", "--min-margin", "--min-coverage"):
            for value in ("nan", "inf"):
                with self.subTest(option=option, value=value):
                    run = subprocess.run([sys.executable, "-m", "policybench", option, value],
                                         cwd=ROOT, capture_output=True, text=True)
                    self.assertEqual(run.returncode, 2)
                    self.assertIn("invalid retrieval thresholds", run.stderr)

    def test_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "run.sqlite"
            out = Path(tmp) / "report.json"
            run = subprocess.run([sys.executable, "-m", "policybench", "--db", str(db),
                                  "--out", str(out)], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertTrue(db.exists())
            self.assertTrue(out.with_suffix(".md").exists())
            report = json.loads(out.read_text())
            self.assertEqual(report["data_quality"]["question_count"], 18)


if __name__ == "__main__":
    unittest.main()
