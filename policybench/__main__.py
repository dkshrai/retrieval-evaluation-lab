"""python -m policybench --help"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
from pathlib import Path
from .ingest import DataValidationError, load_database
from .evaluate import score

ROOT = Path(__file__).resolve().parent.parent


def markdown_report(report: dict) -> str:
    lines = ["# PolicyBench evaluation report", "",
             "Synthetic fictional policy corpus; deterministic BM25 + extractive answer baseline.", "",
             "## Data quality", "",
             "| Check | Value |", "|---|---:|"]
    lines.extend(f"| {key} | {value} |" for key, value in report["data_quality"].items())
    lines.extend(["", "## Configuration", "", "| Parameter | Value |", "|---|---:|"])
    lines.extend(f"| {key} | {value} |" for key, value in report["configuration"].items())
    lines.extend(["", "## Metrics", "", "| Metric | Value |", "|---|---:|"])
    lines.extend(f"| {key} | {value:.1%} |" if value is not None else f"| {key} | N/A |"
                 for key, value in report["metrics"].items())
    lines.extend(["", "## Error analysis", "",
                  "| Question | Category | Expected | Actual | Reason |", "|---|---|---|---|---|"])
    for c in report["cases"]:
        if not c["correct"]:
            lines.append(f"| {c['question_id']} | {c['category']} | {c['expected_doc'] or 'refusal'} | "
                         f"{c['source_doc'] or 'refusal'} | {c['reason']} |")
    lines.extend(["", "## Interpretation", "",
                  "Lexical retrieval can fail on paraphrases and can incorrectly accept a question "
                  "that mentions the right topic but requests information absent from the document. "
                  "This is an illustrative synthetic benchmark, not a production safety guarantee.", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a synthetic policy QA evaluation pipeline.")
    parser.add_argument("--docs", type=Path, default=ROOT / "data/documents.jsonl")
    parser.add_argument("--questions", type=Path, default=ROOT / "data/questions.jsonl")
    parser.add_argument("--db", type=Path, default=ROOT / "reports/policybench.sqlite")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/evaluation.json")
    parser.add_argument("--min-score", type=float, default=3.0)
    parser.add_argument("--min-coverage", type=float, default=0.4)
    parser.add_argument("--min-margin", type=float, default=0.3)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args(argv)
    thresholds = (args.min_score, args.min_coverage, args.min_margin)
    if (not all(math.isfinite(value) for value in thresholds) or args.top_k < 1
            or args.min_score < 0 or not 0 <= args.min_coverage <= 1 or args.min_margin < 0):
        parser.error("invalid retrieval thresholds")
    paths = (args.docs, args.questions, args.db, args.out, args.out.with_suffix(".md"))
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error("input, database, and report paths must be distinct")
    try:
        args.db.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(args.db) as con:
            quality = load_database(con, args.docs, args.questions)
            report = score(con, min_score=args.min_score, min_coverage=args.min_coverage,
                           min_margin=args.min_margin, top_k=args.top_k)
        report["data_quality"] = quality
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        args.out.with_suffix(".md").write_text(markdown_report(report), encoding="utf-8")
        print(json.dumps({"metrics": report["metrics"], "counts": report["counts"]}, indent=2))
        print(f"Reports: {args.out} and {args.out.with_suffix('.md')}")
    except (DataValidationError, OSError, sqlite3.Error) as e:
        parser.exit(2, f"policybench: {e}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
