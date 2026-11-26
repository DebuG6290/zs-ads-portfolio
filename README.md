# ZS ADS portfolio

Two pharma modeling projects and a DocSync retrieval evaluation. Each benchmark has a command-line entry point, a pinned data snapshot or source reference, and machine-readable results.

## 1. Pharmacovigilance literature triage

Rank published case-report sentences for an analyst to review for possible adverse drug events. ADE Corpus V2 contained 23,516 annotation and negative-text rows. Deduplication produced **20,960 article–sentence pairs**. The grouped split assigns each PubMed article and identical normalized sentence to a single split. The holdout contains **4,193 pairs from 586 articles**, including 857 positives.

| Model | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|
| Word TF-IDF + logistic regression | 63.6% | 72.5% | 67.8% | 73.2% |
| Word TF-IDF + linear SVM | 63.6% | 72.1% | 67.6% | 73.0% |
| Word and character TF-IDF + linear SVM | **64.7%** | **76.7%** | **70.2%** | **76.4%** |
| Word and character TF-IDF + two-hidden-layer MLP | 67.3% | 69.1% | 68.2% | 72.9% |

Model selection used validation average precision. The threshold for each model maximized positive-class F1 on validation. The selected SVM queued **1,016 of 4,193** sentences and surfaced **657 of 857** positives. Its article-cluster bootstrap 95% F1 interval was **67.4% to 72.8%**. The comparison covers annotation agreement and reviewer prioritization on this corpus.

- **Algorithm choices.** Character trigrams through five-grams give the SVM lexical signals for unfamiliar drug and event words. The MLP produced higher precision and lower recall at its validation-selected threshold. At a fixed 25% review budget, the two models recovered 77.8% and 75.4% of positives, respectively.
- **Error analysis.** A rank-spaced sample of 26 errors covers rare drug-event combinations, attribution, negation, and annotation boundaries. [Error audit](results/ade_error_audit.md)
- **BiomedBERT.** The optional fine-tuning entry point reuses the article split and scorer. Checkpoint and PyTorch downloads timed out, so the measured table covers the four models above. [Microsoft BiomedBERT](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract)

## 2. NHS prescription-volume forecasting

The target is dispensed prescription items for **semaglutide, tirzepatide, liraglutide, and dapagliflozin** in England. A separate pooled panel forecasts the three-drug GLP-1 cohort defined by the source for **30 consistently reported Integrated Care Boards**. The ingestion check reconciles the full regional cohort totals with the national GLP-1 totals in each of 53 shared months. The stable regional panel excludes predecessor and replacement codes affected by the April 2026 reporting change.

| Holdout | Horizon | Strongest simple baseline WAPE | LightGBM WAPE | Relative error reduction |
|---|---:|---:|---:|---:|
| National, four medicines | 1 month | 13.58% | **11.87%** | 12.6% |
| National, four medicines | 3 months | 17.92% | **15.42%** | 14.0% |
| Stable ICB GLP-1 panel | 1 month | 12.48% | **10.59%** | 15.2% |
| Stable ICB GLP-1 panel | 3 months | 17.47% | **16.20%** | 7.3% |

The target holdout covers **October 2025 to September 2026**. Each expanding-window model uses items and labels that would be available with a two-month publication lag. The six-month model-selection window closes by the first holdout origin's data cutoff. The three baselines are last available month, same month of prior year, and damped Holt–Winters on log items. The table uses the strongest simple baseline on the same test rows. The JSON records models selected on the earlier validation window.

LightGBM uses recent log growth, rolling variation, and month-season features. National WAPE weights item volume. Semaglutide favored the last-available baseline at both horizons, even though LightGBM won the four-drug aggregate. In the largest national error, the three-month forecast overpredicted August 2026 dapagliflozin items by roughly 671,000 after the observed series fell sharply from July.

## 3. DocSync retrieval evaluation

Measure whether a code change retrieves the documentation sections that should be reviewed. The cases contain **14 real code changes in HTTPX and Starlette** and **26 relevant section labels** mapped from the corresponding documentation changes to pre-change sections. Each query comes from the production-code diff. Candidates are indexed from the exact parent commit. The scorer reuses DocSync's Markdown parsing and macro Recall@k semantics.

| Retrieval method | Macro Recall@5 | nDCG@10 | Warm p95 query time |
|---|---:|---:|---:|
| BM25 | **57.1%** | 0.546 | 1.23 ms |
| Dense TF-IDF + truncated SVD | 45.2% | 0.409 | 1.15 ms |
| Reciprocal rank fusion | 44.6% | 0.478 | 2.44 ms |
| Fusion + symbol and title reranking | 50.0% | **0.554** | 3.09 ms |

BM25 is the measured choice for finding the most relevant sections within a five-section review budget. The symbol-aware reranker moved ranked results slightly higher by nDCG@10. Timing is local CPU query time after indexing and warmup, with seven measurements per change. The benchmark describes this particular sample of changes with identifiable documentation edits.

The existing FastEmbed MiniLM option can use a local cache or a public model download. The pretrained download timed out here, so the measured dense results use latent semantic analysis. [DocSync evaluation architecture](https://github.com/DebuG6290/ai-docsync/blob/main/docs/EVALUATION_ARCHITECTURE.md)

## Reproduce the results

Tested with Python 3.12. Run from the extracted folder.

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m ads_portfolio.ade
python -m ads_portfolio.forecast --national-extra data/nhs_dapagliflozin_2026-09.csv
python -m ads_portfolio.docsync_eval
~~~

The adverse-event command fetches two public ADE files from a pinned GitHub revision and validates their blob hashes. With the files already downloaded, point it at their folder with `--data-dir`. The review queue includes article IDs, sentence hashes, labels, scores, and queue flags. `--include-text` adds the sentences for a local review. The supplied queue includes only identifiers and scores.

The DocSync benchmark uses its bundled compressed fixture. If the `docsync` package is available on `PYTHONPATH`, the evaluator imports the live parser and metric implementations from that checkout. The bundled copies mirror the pinned source for a standalone run.

Optional pretrained experiments write to separate output directories.

~~~bash
python -m pip install -r requirements-biomedbert.txt
python -m ads_portfolio.biomedbert --out results-bio
python -m pip install fastembed
python -m ads_portfolio.docsync_eval --embedder minilm --out results-minilm
~~~

Use `--checkpoint` for a downloaded BiomedBERT folder or `--revision` to pin a Hub checkpoint. MiniLM runs can use `--cache-dir` to load existing FastEmbed weights. The optional pretrained paths remain unbenchmarked.

## Draft CV bullets

- Built a pharmacovigilance text triage pipeline on **20,960** labeled examples, achieving **70.2% F1 and 76.7% recall** on **4,193 article-grouped holdout sentences** using TF-IDF and linear SVM.
- Benchmarked LightGBM for **four NHS medicines**, reducing three-month forecast WAPE from **17.9% to 15.4%** against the strongest simple baseline on a 12-month holdout.
- Built a DocSync retrieval benchmark on **14 pinned code changes**, comparing BM25, dense retrieval, and reranking, with BM25 achieving **57.1% Recall@5**.

## Evidence files

| Project | Metrics | Row-level evidence |
|---|---|---|
| Adverse-event triage | `ade_metrics.json` | `ade_ranked_review.csv` and the 26-error audit |
| Prescription forecast | `forecast_metrics.json` | `forecast_predictions.csv`, `forecast_scorecard.csv`, `forecast_by_series.csv` |
| DocSync retrieval | `docsync_metrics.json` | `docsync_rankings.csv`, including missed section IDs |

All metrics and row-level evidence are under `results/`. Dataset references and redistribution terms appear in [data attribution](data/ATTRIBUTION.md).
