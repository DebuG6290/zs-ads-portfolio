# ZS ADS portfolio

Three projects on drug-safety text triage, prescription forecasting, and code-to-documentation retrieval. Each has a runnable workflow, a benchmark, test coverage, and evidence that can be inspected row by row.

| Project | Measured result | Example or evidence |
|---|---|---|
| Adverse-event triage | **70.2% F1 and 76.7% recall** on 4,193 sentences from held-out articles | [Ranked example queue](examples/ade_queue.csv) · [Metrics](results/ade_metrics.json) |
| NHS prescription forecasting | **17.9% to 15.3% three-month WAPE** for four medicines using validation-based model choices | [Model assignments](results/forecast_policy_assignments.csv) · [Policy scorecard](results/forecast_policy_scorecard.csv) |
| DocSync retrieval | **57.1% Recall@5 and 76.8% Recall@10** with BM25 on 14 real code changes | [HTTPX replay](examples/docsync_httpx_review.csv) · [Rankings](results/docsync_rankings.csv) |

**Interview preparation.** [Week 1 learning workbook and hands-on lab](docs/week-1/README.md)

## Illustrated project guides

| Project | Read on GitHub | Printable edition |
|---|---|---|
| Finding possible medicine side effects in published reports | [Start with the safety analyst’s day](docs/medicine-safety-triage.md) | [12-page PDF](docs/medicine-safety-triage.pdf) |
| Forecasting NHS prescription volumes | [Start with the planner’s decision](docs/prescription-volume-forecasting.md) | [13-page PDF](docs/prescription-volume-forecasting.pdf) |

## 1. Adverse-event literature triage

Use a ranked queue to prioritize which published case-report sentences an analyst reviews. ADE Corpus V2 provided **20,960 deduplicated article–sentence pairs**. The split keeps each article and identical normalized sentences together. The holdout has **4,193 sentences from 586 articles**, including 857 positives.

| Model | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|
| Word TF-IDF + logistic regression | 63.6% | 72.5% | 67.8% | 73.2% |
| Word TF-IDF + linear SVM | 63.6% | 72.1% | 67.6% | 73.0% |
| Word + character TF-IDF + linear SVM | **64.7%** | **76.7%** | **70.2%** | **76.4%** |
| Word + character NB-SVM | 64.7% | 67.9% | 66.3% | 70.7% |
| Word + character TF-IDF + two-hidden-layer MLP | 67.3% | 69.1% | 68.2% | 72.9% |

**Model choice.** The TF-IDF SVM led on validation average precision. It queued **1,016 of 4,193** sentences and captured **657 of 857** holdout positives, with a 95% article-cluster bootstrap F1 interval of **67.4% to 72.8%**. NB-SVM weights binary n-grams by smoothed class log-count ratios. The extra comparison supports keeping word and character TF-IDF as the scoring default for this corpus. [NB-SVM reference](https://collaborate.princeton.edu/en/publications/baselines-and-bigrams-simple-good-sentiment-and-topic-classificat/) · [26-error audit](results/ade_error_audit.md)

**Try new text.** Supply a CSV with unique `id` and `text` columns. The command fits the selected model on the training groups, sets the threshold on validation, and outputs ranked IDs and decision scores. The optional limit caps the shortlist at your review capacity. The bundled example sentences are synthetic.

~~~bash
python -m ads_portfolio.ade_score --input examples/ade_input.csv --review-limit 3 --out outputs/ade_queue.csv
~~~

## 2. NHS prescription-volume forecasting

Forecast monthly dispensed prescription items for **semaglutide, tirzepatide, liraglutide, and dapagliflozin**. A separate panel covers the source-defined GLP-1 cohort for **30 consistently reported NHS Integrated Care Boards**. The time-series backtest uses a two-month source-publication lag and a 12-month target holdout ending September 2026. [Data and provenance](data/ATTRIBUTION.md)

**Model choice.** The new policy picks a model per medicine or board and horizon from six pre-holdout validation months. Selection falls back to the scope-level winner if a series has fewer than four valid months. An availability check ensures the validation months were published by the first holdout cutoff.

| Test scope | Horizon | Strongest simple baseline | All LightGBM | Validation-selected model per series |
|---|---:|---:|---:|---:|
| National, four medicines | 1 month | 13.58% | **11.87%** | 13.58% |
| National, four medicines | 3 months | 17.92% | 15.42% | **15.31%** |
| Stable regional panel | 1 month | 12.48% | **10.59%** | 17.48% |
| Stable regional panel | 3 months | 17.47% | **16.20%** | 22.41% |

The table reports WAPE, so high-volume series receive more weight. Three-month model selection also improved equal-weight **mean medicine WAPE from 16.56% to 14.74%** versus all LightGBM. The policy chose the last available month for semaglutide and liraglutide, and LightGBM for dapagliflozin and tirzepatide. All-LightGBM performed best in the regional holdout, where selection from short individual histories transferred poorly. The largest single national miss was a three-month overforecast of August 2026 dapagliflozin by about 671,000 items. [Per-medicine and board errors](results/forecast_policy_by_series.csv)

**Recompute model choices from the saved backtest.**

~~~bash
python -m ads_portfolio.forecast_policy
~~~

## 3. DocSync retrieval

Rank documentation sections for review after a Python change. The benchmark uses **14 real HTTPX and Starlette code changes** and **26 relevant section labels**. Queries come from production-source diffs and candidates come from the exact parent revision.

![DocSync macro recall at review budgets of one, three, five and ten sections](assets/docsync-review-budget.png)

| Retrieval method | Recall@3 | Recall@5 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 44.0% | **57.1%** | **76.8%** | 0.546 |
| Dense TF-IDF + SVD | 36.9% | 45.2% | 49.4% | 0.409 |
| Reciprocal rank fusion | 40.5% | 44.6% | 64.9% | 0.478 |
| Fusion + symbol and title reranking | **48.8%** | 50.0% | 70.8% | **0.554** |

**Review tradeoff.** Symbol reranking places more relevant sections near the top at a three-section budget. BM25 captures more at five and ten. This is a small benchmark of changes with identifiable documentation edits. [Per-case misses and timings](results/docsync_rankings.csv)

**Try a new Git diff.** Run the reviewer against two revisions in a local Python checkout. It reads base-revision Markdown under `docs/` and outputs section IDs, file paths, and line ranges. An isolated replay of the change that made HTTPX's `raise_for_status()` chainable recovered both labelled sections in the first five suggestions, at ranks one and four. [Upstream change](https://github.com/encode/httpx/commit/9415af643f23600403740baad0a466edc5cdbec1) · [Replay CSV](examples/docsync_httpx_review.csv)

~~~bash
python -m ads_portfolio.docsync_review --repo /path/to/python-repo --base 'HEAD~1' --head HEAD --limit 5 --out outputs/docsync_review.csv
~~~

Use `--docs-prefix` for another Markdown directory and `--source-prefix` to limit the Python changes to a package. The evaluator also reuses the existing [DocSync parsing and evaluation design](https://github.com/DebuG6290/ai-docsync/blob/main/docs/EVALUATION_ARCHITECTURE.md).

## Reproduce the benchmarks

Run from the repo root with Python 3.12 and Git.

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m ads_portfolio.ade
python -m ads_portfolio.forecast --national-extra data/nhs_dapagliflozin_2026-09.csv
python -m ads_portfolio.forecast_policy
python -m ads_portfolio.docsync_eval
~~~

The ADE commands fetch and verify the two pinned corpus files. Use `--data-dir` with a local copy. The forecast and DocSync fixtures are bundled. The DocSync evaluator can import the live parser and metrics from an installed `docsync` checkout and has bundled equivalents for a standalone run. To regenerate the figure, install Matplotlib and run `python scripts/plot_review_budget.py`.

### Optional pretrained runs

The reported scores use the executed local models above. The following runners keep BiomedBERT and MiniLM experiments in separate outputs.

~~~bash
python -m pip install -r requirements-biomedbert.txt
python -m ads_portfolio.biomedbert --out results-bio
python -m pip install fastembed
python -m ads_portfolio.docsync_eval --embedder minilm --out results-minilm
~~~

Use `--checkpoint` for a downloaded BiomedBERT folder, `--revision` to pin a Hub revision, or `--cache-dir` to point FastEmbed at cached MiniLM weights.

## Draft CV bullets

- Built an adverse-event triage queue using TF-IDF and linear SVM, achieving **70.2% F1 and 76.7% recall** on **4,193 article-grouped holdout sentences**.
- Reduced national **three-month WAPE from 17.9% to 15.3%** for four NHS medicines in a lag-aware, 12-month holdout using LightGBM and validation-based model selection.
- Built a Git-diff documentation reviewer and benchmarked it on **14 pinned code changes**, achieving **76.8% Recall@10** with BM25.
