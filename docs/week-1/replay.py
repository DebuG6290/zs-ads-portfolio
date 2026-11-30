"""Work the Week 1 held-out benchmark using only Python and SQLite."""
from __future__ import annotations

import argparse
import csv
import sqlite3
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_rows(path=None):
    if path is None:
        path = HERE / "data" / "ade_ranked_review.csv"
        if not path.is_file() and len(HERE.parents) > 1:
            path = HERE.parents[1] / "results" / "ade_ranked_review.csv"
    with Path(path).open(encoding="utf-8", newline="") as handle:
        data = [
            (int(r["rank"]), r["pmid"], r["sentence_sha256"], int(r["label"]),
             float(r["score"]), int(r["queued"]))
            for r in csv.DictReader(handle)
        ]
    data.sort()
    if not data or [r[0] for r in data] != list(range(1, len(data)+1)):
        raise ValueError("The archive must have consecutive unique ranks beginning at 1.")
    if len({(r[1], r[2]) for r in data}) != len(data):
        raise ValueError("Duplicate article-sentence key.")
    return data


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def precision_recall_at_k(data, k):
    if not 1 <= k <= len(data):
        raise ValueError(f"Use a budget from 1 through {len(data)}.")
    found = sum(row[3] for row in data[:k])
    all_positive = sum(row[3] for row in data)
    return k, found, rate(found, k), rate(found, all_positive), all_positive - found


def make_table(rows):
    db = sqlite3.connect(":memory:")
    db.execute("""CREATE TABLE ade (
        rank INTEGER PRIMARY KEY, pmid TEXT, sentence_sha256 TEXT,
        label INTEGER CHECK (label IN (0,1)), score REAL,
        queued INTEGER CHECK (queued IN (0,1)), UNIQUE(pmid, sentence_sha256)
    )""")
    db.executemany("INSERT INTO ade VALUES (?, ?, ?, ?, ?, ?)", rows)
    return db


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Optional archive path")
    parser.add_argument("--burden", type=int, nargs="+", default=[250, 500, 750, 1016])
    args = parser.parse_args()
    data = load_rows(args.csv)
    print("Budget, relevant, precision, recall, positives outside")
    for budget in args.burden:
        print(precision_recall_at_k(data, budget))
    with closing(make_table(data)) as db:
        sql = (HERE / "practice.sql").read_text(encoding="utf-8")
        for statement in sql.split(";"):
            if statement.strip():
                query = db.execute(statement)
                print([col[0] for col in query.description])
                for row in query.fetchall():
                    print(row)


if __name__ == "__main__":
    main()
