# DocSync Retrieval

[Portfolio home](../../README.md) · [Example reviewer output](../../examples/docsync_httpx_review.csv) · [Per-case rankings](../../results/docsync_rankings.csv)

Identify the documentation sections an engineer should review after a Python code change. The workflow turns a Git diff into a search query and returns ranked section IDs, file paths and line ranges from the pre-change documentation.

## Run the pinned benchmark

Use Python 3.12. Run from the portfolio root.

~~~bash
python -m pip install -r requirements.txt
python -m projects.docsync_retrieval.benchmark --out outputs/docsync/benchmark
~~~

The bundled fixture contains **14 real changes from HTTPX and Starlette** and **26 relevant section labels**. Queries use source diffs and candidates come from the exact parent revision. The labels are derived from the accompanying upstream documentation changes. [Fixture and attribution](../../data/ATTRIBUTION.md#docsync-retrieval)

## Compare retrieval methods

| Method | Recall@3 | Recall@5 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 44.0% | **57.1%** | **76.8%** | 0.546 |
| Dense TF-IDF + SVD | 36.9% | 45.2% | 49.4% | 0.409 |
| Reciprocal rank fusion | 40.5% | 44.6% | 64.9% | 0.478 |
| Fusion + symbol and title reranking | **48.8%** | 50.0% | 70.8% | **0.554** |

Recall reports the average share of labelled relevant sections recovered within a review budget. Symbol reranking puts more relevant sections in the first three suggestions on this fixture. BM25 recovers more at five and ten. The benchmark covers changes with identifiable documentation edits, so these scores measure ranking on that sample. [Metrics by repository](../../results/docsync_metrics.json)

![Recall at review budgets of one, three, five and ten sections](../../assets/docsync-review-budget.png)

## Review a new diff

Use a local Git checkout with both revisions available. This example uses the newest commit and its parent.

~~~bash
python -m projects.docsync_retrieval.review --repo /path/to/python-repo --base "HEAD~1" --head HEAD --limit 5 --out outputs/docsync/review.csv
~~~

The reviewer reads Markdown from `docs/` in the base revision. Set `--docs-prefix` for a different Markdown directory and `--source-prefix` to focus on one Python package. In the pinned HTTPX example, the two labelled sections were ranked first and fourth after the change that made `raise_for_status()` chainable. [Upstream commit](https://github.com/encode/httpx/commit/9415af643f23600403740baad0a466edc5cdbec1) · [Saved replay](../../examples/docsync_httpx_review.csv)

| File | Role |
|---|---|
| [benchmark.py](benchmark.py) | Query extraction, BM25 and dense indexes, fusion, reranking and evaluation |
| [review.py](review.py) | Local Git diff and CSV recommendations |
| [_markdown_sections.py](_markdown_sections.py) and [_docsync_metrics.py](_docsync_metrics.py) | Bundled equivalents for environments without an installed DocSync package |

The benchmark uses a local latent TF-IDF index by default. The optional MiniLM path requires `fastembed`. Run `python -m projects.docsync_retrieval.benchmark --embedder minilm --out outputs/docsync/minilm` for a separate comparison, with `--cache-dir` for an existing model cache. [DocSync evaluation architecture](https://github.com/DebuG6290/ai-docsync/blob/main/docs/EVALUATION_ARCHITECTURE.md)
