"""Rank new sentences for an adverse-event literature review queue."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .benchmark import TRIAGE_MODELS, make_triage_model, normalize_text
from .benchmark import pick_threshold, read_corpus, split_data


def read_input(input_path):
    with input_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"id", "text"}.issubset(reader.fieldnames or []):
            raise ValueError("Input CSV must have id and text columns")
        rows = [(row["id"], normalize_text(row["text"] or "")) for row in reader]
    if not rows or any(not item_id or not item_id.strip() or not text for item_id, text in rows):
        raise ValueError("Supply at least one row, with a nonempty id and text on every row")
    if len({item_id for item_id, _ in rows}) != len(rows):
        raise ValueError("Input ids must be unique")
    return rows


def build_queue(row_ids, scores, threshold, review_limit):
    if review_limit is not None and review_limit < 1:
        raise ValueError("Review limit must be positive")
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(row_ids),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite decision score per row")
    ordered = np.argsort(-scores, kind="stable")
    return [
        {
            "id": row_ids[position], "rank": rank,
            "decision_score": float(scores[position]),
            "queue_for_review": int(scores[position] >= threshold
                                    and (review_limit is None or rank <= review_limit)),
        }
        for rank, position in enumerate(ordered, 1)
    ]


def score_input(input_path, output_path, data_dir, model_name, review_limit):
    rows = read_input(input_path)
    ids, sentences = zip(*rows)
    samples = read_corpus(data_dir)
    train, validation, _ = split_data(samples)
    model = make_triage_model(model_name)
    model.fit(samples.text[train], samples.labels[train])
    threshold, _ = pick_threshold(
        samples.labels[validation], model.decision_function(samples.text[validation]),
    )
    queue = build_queue(ids, model.decision_function(sentences), threshold, review_limit)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(queue[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(queue)
    return {
        "model": model_name, "validation_threshold": threshold, "rows": len(queue),
        "queued": sum(row["queue_for_review"] for row in queue), "output": str(output_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--model", choices=TRIAGE_MODELS, default=TRIAGE_MODELS[0])
    parser.add_argument("--review-limit", type=int, help="Maximum number of rows to queue")
    args = parser.parse_args()
    if args.review_limit is not None and args.review_limit < 1:
        parser.error("--review-limit must be positive")
    try:
        summary = score_input(args.input, args.out, args.data_dir, args.model, args.review_limit)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
