"""Train and score adverse-event triage models using article-grouped splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

SEED = 42
BASE_URL = (
    "https://raw.githubusercontent.com/trunghlt/AdverseDrugReaction/"
    "2851af96e26050cf551a2e1f716ff861f7b1059b/ADE-Corpus-V2/"
)
CORPUS = (
    ("ADE-NEG.txt", "3e5c4756443667b2d9d233d284558673c9d9597f"),
    ("DRUG-AE.rel", "012c897439e25d92dde23b636d49a9d1bc284642"),
)
TRIAGE_MODELS = ("word_char_tfidf_svm", "word_char_nb_svm")


@dataclass(frozen=True)
class Samples:
    pmids: np.ndarray
    text: np.ndarray
    labels: np.ndarray
    groups: np.ndarray


def read_corpus(data_dir: Path | None) -> Samples:
    annotations = defaultdict(set)
    for label, (filename, expected_sha) in enumerate(CORPUS):
        if data_dir is None:
            with urlopen(BASE_URL + filename, timeout=45) as source:
                data = source.read(4_000_001)
        else:
            data = (data_dir / filename).read_bytes()
        blob_sha = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if blob_sha != expected_sha:
            raise ValueError(f"{filename} does not match the pinned ADE Corpus V2 snapshot")
        for line in data.decode("utf-8").splitlines():
            pmid, sentence = line.split("|")[:2] if label else line.split(" NEG ", 1)
            sentence = normalize_text(sentence)
            if sentence:
                annotations[(pmid, sentence)].add(label)
    rows = sorted(
        (pmid, sentence, next(iter(labels)))
        for (pmid, sentence), labels in annotations.items()
        if len(labels) == 1
    )
    pmids, sentences, labels = zip(*rows)
    return Samples(
        np.asarray(pmids), np.asarray(sentences), np.asarray(labels),
        group_documents(pmids, sentences),
    )


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def group_documents(pmids, sentences) -> np.ndarray:
    """Link articles sharing an identical normalized sentence before splitting."""
    parents = {pmid: pmid for pmid in pmids}
    first_article = {}

    def root(article):
        while parents[article] != article:
            parents[article] = parents[parents[article]]
            article = parents[article]
        return article

    for pmid, sentence in zip(pmids, sentences, strict=True):
        previous = first_article.setdefault(sentence, pmid)
        parents[root(pmid)] = root(previous)
    return np.asarray([root(pmid) for pmid in pmids])


def split_data(samples: Samples):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = [
        fold
        for _, fold in splitter.split(samples.text, samples.labels, groups=samples.groups)
    ]
    train, validation, test = np.concatenate(folds[2:]), folds[1], folds[0]
    for first, second in ((train, validation), (train, test), (validation, test)):
        if set(samples.pmids[first]) & set(samples.pmids[second]):
            raise ValueError("A source article occurs in two splits")
        if set(samples.text[first]) & set(samples.text[second]):
            raise ValueError("An identical sentence occurs in two splits")
    return train, validation, test


def word_tfidf(max_features=None):
    return TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=max_features,
    )


def mixed_tfidf(max_features=None):
    return FeatureUnion([
        ("words", word_tfidf(max_features)),
        ("characters", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
            max_features=max_features,
        )),
    ])


class LogCountRatio(TransformerMixin, BaseEstimator):
    """Weight binary n-gram features by their smoothed class log-count ratios."""

    def fit(self, counts, labels):
        labels = np.asarray(labels)
        positive = 1 + np.asarray(counts[labels == 1].sum(axis=0)).ravel()
        negative = 1 + np.asarray(counts[labels == 0].sum(axis=0)).ravel()
        self.ratio_ = np.log(positive / positive.sum()) - np.log(negative / negative.sum())
        return self

    def transform(self, counts):
        return counts.multiply(self.ratio_).tocsr()


def make_triage_model(name):
    if name == "word_char_tfidf_svm":
        return make_pipeline(mixed_tfidf(), LinearSVC(
            C=1, class_weight="balanced", random_state=SEED,
        ))
    if name == "word_char_nb_svm":
        counts = FeatureUnion([
            ("words", CountVectorizer(binary=True, ngram_range=(1, 2), min_df=2)),
            ("characters", CountVectorizer(
                binary=True, analyzer="char_wb", ngram_range=(3, 5), min_df=3,
            )),
        ])
        return make_pipeline(counts, LogCountRatio(), LinearSVC(
            C=0.25, class_weight="balanced", random_state=SEED,
        ))
    raise ValueError(f"Unknown triage model: {name}")


def pick_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros_like(precision), where=(precision + recall) > 0,
    )
    best = int(np.argmax(f1[:-1]))
    return float(thresholds[best]), float(f1[best])


def score_model(labels, scores, threshold, groups):
    positive = labels.astype(bool)
    predicted = scores >= threshold
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    ranked = np.argsort(-scores, kind="stable")
    review_budget = max(1, int(np.ceil(len(labels) / 4)))
    captured = int(labels[ranked[:review_budget]].sum())
    _, group_indices = np.unique(groups, return_inverse=True)
    counts = np.asarray([
        np.bincount(group_indices, weights=mask)
        for mask in (predicted & positive, predicted & ~positive, ~predicted & positive)
    ]).T
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=2000)
    btp, bfp, bfn = (weights @ counts).T
    denom = 2 * btp + bfp + bfn
    ci = np.quantile(np.divide(2 * btp, denom, out=np.zeros_like(btp), where=denom > 0),
                     [0.025, 0.975])
    return {
        "threshold": threshold, "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn), "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "average_precision": float(average_precision_score(labels, scores)),
        "review_share": (tp + fp) / len(labels),
        "recall_at_25pct_review_budget": captured / max(1, int(labels.sum())),
        "f1_article_cluster_ci_95": ci.tolist(),
        "tp": tp, "fp": fp, "fn": fn, "tn": int((~predicted & ~positive).sum()),
    }


def fit_mlp(samples, train, validation):
    vectorizer = mixed_tfidf(max_features=6000)
    x_train = vectorizer.fit_transform(samples.text[train]).astype(np.float32)
    x_val = vectorizer.transform(samples.text[validation]).astype(np.float32)
    y_train = samples.labels[train]
    y_val = samples.labels[validation]
    weights = len(y_train) / (2 * np.bincount(y_train)[y_train])
    model = MLPClassifier(
        hidden_layer_sizes=(96, 32), alpha=0.004, learning_rate_init=0.001,
        batch_size=128, shuffle=False, random_state=SEED,
    )
    rng = np.random.default_rng(SEED)
    best_model, best_ap, epoch_stale, history = None, -1.0, 0, []
    for epoch in range(1, 21):
        order = rng.permutation(len(train))
        model.partial_fit(x_train[order], y_train[order], classes=np.array([0, 1]),
                          sample_weight=weights[order])
        ap = float(average_precision_score(y_val, model.predict_proba(x_val)[:, 1]))
        history.append({"epoch": epoch, "validation_average_precision": ap})
        if ap > best_ap + 1e-5:
            best_model, best_ap, epoch_stale = deepcopy(model), ap, 0
        else:
            epoch_stale += 1
        if epoch_stale >= 4:
            break
    return vectorizer, best_model, history


def run(data_dir, out, include_text=False, baseline_only=False):
    samples = read_corpus(data_dir)
    train, validation, test = split_data(samples)
    out.mkdir(parents=True, exist_ok=True)
    models = {
        "word_tfidf_lr": make_pipeline(word_tfidf(), LogisticRegression(
            C=1, class_weight="balanced", max_iter=500, random_state=SEED,
        )),
        "word_tfidf_svm": make_pipeline(word_tfidf(), LinearSVC(
            C=1, class_weight="balanced", random_state=SEED,
        )),
        **{name: make_triage_model(name) for name in TRIAGE_MODELS},
    }
    outputs = {}
    for name, model in models.items():
        model.fit(samples.text[train], samples.labels[train])
        outputs[name] = (
            model.decision_function(samples.text[validation]),
            model.decision_function(samples.text[test]),
        )
    history = []
    if not baseline_only:
        vectors, mlp, history = fit_mlp(samples, train, validation)
        outputs["word_char_tfidf_mlp"] = tuple(
            mlp.predict_proba(vectors.transform(samples.text[part]).astype(np.float32))[:, 1]
            for part in (validation, test)
        )

    metrics = {}
    queues = {}
    for name, (val_scores, scores) in outputs.items():
        threshold, val_f1 = pick_threshold(samples.labels[validation], val_scores)
        metrics[name] = score_model(samples.labels[test], scores, threshold, samples.groups[test])
        metrics[name]["validation_f1"] = val_f1
        metrics[name]["validation_average_precision"] = float(
            average_precision_score(samples.labels[validation], val_scores)
        )
        queues[name] = (scores, threshold)
    champion = max(metrics, key=lambda name: metrics[name]["validation_average_precision"])
    scores, threshold = queues[champion]
    with (out / "ade_ranked_review.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rank", "pmid", "sentence_sha256", "label", "score", "queued"]
                        + (["sentence"] if include_text else []))
        for rank, position in enumerate(np.argsort(-scores, kind="stable"), 1):
            index = test[position]
            row = [rank, samples.pmids[index],
                   hashlib.sha256(samples.text[index].encode()).hexdigest(),
                   samples.labels[index], f"{scores[position]:.9g}", int(scores[position] >= threshold)]
            writer.writerow(row + ([samples.text[index]] if include_text else []))

    summary = {
        "dataset": "ADE Corpus V2", "seed": SEED, "unique_pairs": len(samples.labels),
        "splits": {
            name: {"pairs": len(indices), "articles": len(set(samples.pmids[indices])),
                   "positive": int(samples.labels[indices].sum())}
            for name, indices in zip(("train", "validation", "test"), (train, validation, test))
        },
        "selected_on_validation_ap": champion, "results": metrics, "mlp_validation_history": history,
    }
    (out / "ade_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Folder with the two verified source files")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--include-text", action="store_true", help="Include source text in the local queue")
    parser.add_argument("--baseline-only", action="store_true", help="Skip training the neural classifier")
    args = parser.parse_args()
    summary = run(args.data_dir, args.out, args.include_text, args.baseline_only)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
