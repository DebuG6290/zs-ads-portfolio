"""Evaluate retrieval of impacted documentation sections at pinned parent commits."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from statistics import median
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

try:
    from docsync.evaluation.metrics import distribution, recall_at_k
    from docsync.repository.markdown_sections import parse_sections
except ModuleNotFoundError as error:
    if error.name != "docsync":
        raise
    from ._docsync_metrics import distribution, recall_at_k
    from ._markdown_sections import parse_sections

IDENTIFIER = re.compile(r"[a-zA-Z][a-zA-Z0-9_]+")
CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
EXCLUDED = ENGLISH_STOP_WORDS | {"self", "cls", "elif", "def", "dict", "bool", "int", "str", "false"}
HUNK = re.compile(r"^@@.*?@@\s*(.*)$")
DEFINITIONS = re.compile(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z_0-9]*)")
DIFF_BUDGET = 250
K = 5
REVIEW_BUDGETS = (1, 3, 5, 10)


def tokens(text):
    words = []
    for identifier in IDENTIFIER.findall(text):
        word = identifier.casefold()
        if word not in EXCLUDED:
            words.append(word)
        parts = [p.casefold() for p in CAMEL.split(identifier.replace("_", " ")) if p]
        pieces = [piece for group in parts for piece in group.split()
                  if len(piece) > 1 and piece not in EXCLUDED and piece != word]
        words.extend(pieces)
    return words


def query_from_diff(code):
    fragments, symbols = [], []
    for change in code:
        fragments.append(Path(change["path"]).stem)
        for line in change["hunks"]:
            match = HUNK.match(line)
            content = match.group(1) if match else line[1:].strip()
            if content.startswith(("import ", "from ", "# noqa")):
                continue
            fragments.append(content)
            symbols.extend(DEFINITIONS.findall(content))
    query = " ".join((*dict.fromkeys(symbols), *fragments))
    return " ".join(query.split()[:DIFF_BUDGET]), tuple(dict.fromkeys(symbols))


class BM25Index:
    def __init__(self, texts):
        self.counts = [Counter(tokens(text)) for text in texts]
        self.lengths = np.asarray([sum(counter.values()) for counter in self.counts])
        self.average_length = max(1.0, float(self.lengths.mean()))
        postings = defaultdict(list)
        for idx, counts in enumerate(self.counts):
            for word, count in counts.items():
                postings[word].append((idx, count))
        self.postings = {
            word: (np.asarray(pairs, dtype=np.int64),
                   np.log(1 + (len(texts) - len(pairs) + 0.5) / (len(pairs) + 0.5)))
            for word, pairs in postings.items()
        }

    def score(self, query):
        scores = np.zeros(len(self.lengths))
        k1, b = 1.2, 0.75
        for word, n in Counter(tokens(query)).items():
            if word not in self.postings:
                continue
            posting, idf = self.postings[word]
            index, tf = posting.T
            norm = k1 * (1 - b + b * self.lengths[index] / self.average_length)
            scores[index] += np.log1p(n) * idf * tf * (k1 + 1) / (tf + norm)
        return scores


class LatentIndex:
    """Fit a dense latent-semantic index on the parent snapshot without case labels."""

    def __init__(self, texts):
        self.vectors = TfidfVectorizer(
            tokenizer=tokens, token_pattern=None, min_df=1, sublinear_tf=True,
        )
        data = self.vectors.fit_transform(texts)
        self.reduction = TruncatedSVD(min(64, data.shape[0] - 1, data.shape[1] - 1),
                                      random_state=42)
        self.documents = normalize(self.reduction.fit_transform(data))

    def score(self, query):
        vector = normalize(self.reduction.transform(self.vectors.transform([query])))
        return self.documents @ vector[0]


class EmbeddingIndex:
    """Use the configured DocSync encoder when FastEmbed weights are available."""

    def __init__(self, encoder, texts, memo):
        self.encoder = encoder
        missing = list(dict.fromkeys(text for text in texts if text not in memo))
        if missing:
            memo.update(zip(missing, encoder.embed(missing), strict=True))
        self.documents = normalize(np.asarray([memo[text] for text in texts]))

    def score(self, query):
        return self.documents @ normalize(np.asarray(list(self.encoder.embed([query]))))[0]


def ranking(scores):
    return np.argsort(-scores, kind="stable")


def reciprocal_rank_fusion(*ranks):
    fused = np.zeros(len(ranks[0]))
    for order in ranks:
        fused[order] += 1 / (60 + np.arange(1, len(order) + 1))
    return fused


def rerank(fused, sections, bm25, query, symbols):
    candidate_ids = ranking(fused)[:25]
    delta_terms = set(tokens(query))
    full_symbols = {symbol.casefold() for symbol in symbols}
    adjusted = fused.copy()
    for idx in candidate_ids:
        heading_terms = set(tokens(sections[idx].heading))
        title_matches = len(delta_terms & heading_terms)
        symbol_matches = len(full_symbols & bm25.counts[idx].keys())
        adjusted[idx] += 0.0015 * title_matches + 0.003 * np.log1p(symbol_matches)
    return ranking(adjusted)


def ndcg(retrieved, relevant, k=10):
    weights = 1 / np.log2(np.arange(2, k + 2))
    dcg = sum(weights[i] for i, item in enumerate(retrieved[:k]) if item in relevant)
    return float(dcg / weights[:len(relevant)].sum())


def measure(case, sections, encoder, embedding_cache, repeats):
    ids = np.array([s.section_id for s in sections])
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate section identifier at {case['parent'][:10]}")
    truth = set(case["relevant_section_ids"])
    if not truth or not truth.issubset(ids):
        raise ValueError(f"Invalid benchmark labels for {case['commit'][:10]}: {truth - set(ids)}")
    query, symbols = query_from_diff(case["code"])
    if not query:
        raise ValueError(f"No source diff for {case['commit'][:10]}")
    texts = [f"{section.path} {section.text}" for section in sections]
    start_index = perf_counter_ns()
    bm25 = BM25Index(texts)
    dense = LatentIndex(texts) if encoder is None else EmbeddingIndex(encoder, texts, embedding_cache)
    index_ms = (perf_counter_ns() - start_index) / 1e6
    bm25.score(query)
    dense.score(query)
    timings = defaultdict(list)
    for _ in range(repeats):
        t0 = perf_counter_ns()
        sparse_order = ranking(bm25.score(query))
        t1 = perf_counter_ns()
        dense_order = ranking(dense.score(query))
        t2 = perf_counter_ns()
        fused = reciprocal_rank_fusion(sparse_order, dense_order)
        hybrid = ranking(fused)
        t3 = perf_counter_ns()
        reranked = rerank(fused, sections, bm25, query, symbols)
        t4 = perf_counter_ns()
        for model, elapsed in (("bm25", t1-t0), ("dense", t2-t1), ("rrf", t3-t0),
                               ("rrf_symbol_rerank", t4-t0)):
            timings[model].append(elapsed / 1e6)
    output = []
    for name, order in (("bm25", sparse_order), ("dense", dense_order), ("rrf", hybrid),
                        ("rrf_symbol_rerank", reranked)):
        retrieved = ids[order].tolist()
        output.append({
            "model": name, "repository": case["repository"], "commit": case["commit"],
            "parent": case["parent"], "title": case["title"], "candidate_sections": len(sections),
            "index_ms": index_ms, "warm_query_ms": median(timings[name]),
            "ndcg_at_10": ndcg(retrieved, truth),
            "relevant_section_ids": sorted(truth), "retrieved_section_ids": retrieved[:10],
            "top_5_relevant_hits": len(set(retrieved[:K]) & truth),
            "missed_at_5": sorted(truth - set(retrieved[:K])),
        })
    return output


def aggregate(rows):
    return {
        "recall_at_5": recall_at_k(rows, K),
        "recall_by_review_budget": {
            str(budget): recall_at_k(rows, budget)["value"] for budget in REVIEW_BUDGETS
        },
        "ndcg_at_10": float(np.mean([row["ndcg_at_10"] for row in rows])),
        "warm_query_ms": distribution([row["warm_query_ms"] for row in rows]),
        "relevant_hits_at_5": sum(row["top_5_relevant_hits"] for row in rows),
        "relevant_sections": sum(len(row["relevant_section_ids"]) for row in rows),
    }


def run(dataset, out, embedder="lsa", cache_dir=None, repeats=7):
    raw = dataset.read_bytes()
    source = json.loads(gzip.decompress(raw))
    encoder = None
    if embedder == "minilm":
        from fastembed import TextEmbedding
        encoder = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2",
                                cache_dir=str(cache_dir) if cache_dir else None, threads=1)
    parsed, embeddings = {}, {}
    collected = []
    for case in source["cases"]:
        sections = []
        for record in case["docs"]:
            key = (record["path"], record["blob"])
            if key not in parsed:
                parsed[key] = parse_sections(record["path"], source["blobs"][record["blob"]])
            sections.extend(parsed[key])
        collected.extend(measure(case, sections, encoder, embeddings, repeats))

    models = {name: [row for row in collected if row["model"] == name]
              for name in sorted({row["model"] for row in collected})}
    repositories = sorted({row["repository"] for row in collected})
    summary = {
        "case_count": len(source["cases"]), "repositories": repositories,
        "dataset_sha256": hashlib.sha256(raw).hexdigest(), "embedder": embedder,
        "timing_repeats": repeats,
        "results": {name: aggregate(rows) for name, rows in models.items()},
        "by_repository": {
            repo: {name: aggregate([row for row in rows if row["repository"] == repo])
                   for name, rows in models.items()}
            for repo in repositories
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "docsync_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out / "docsync_rankings.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(collected[0]), lineterminator="\n")
        writer.writeheader()
        for row in collected:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value
                             for key, value in row.items()})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/docsync_benchmark.json.gz"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--embedder", choices=("lsa", "minilm"), default="lsa")
    parser.add_argument("--cache-dir", type=Path, help="Existing FastEmbed model cache")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print(json.dumps(run(args.dataset, args.out, args.embedder, args.cache_dir, args.repeats), indent=2))


if __name__ == "__main__":
    main()
