# Adverse-Event Literature Triage

[Portfolio index](https://github.com/DebuG6290/zs-ads-portfolio) · [Example review queue](examples/ade_queue.csv) · [Benchmark metrics](results/ade_metrics.json)

Prioritize the case-report sentences a drug-safety reviewer opens first. The workflow scores each sentence, ranks the input and marks a review shortlist. A reviewer can then examine the source passage and its context.

## Try the reviewer workflow

Use Python 3.12. The first command installs the pinned text-model dependencies. The last command ranks six synthetic examples.

~~~bash
git clone https://github.com/DebuG6290/adverse-event-literature-triage.git
cd adverse-event-literature-triage
python -m pip install -r requirements.txt
python -m adverse_event_triage.score --input examples/ade_input.csv --review-limit 3 --out outputs/triage/queue.csv
~~~

The input CSV has unique `id` values and a `text` column. The output includes all inputs in rank order with a decision score and queue flag. The limit caps how many sentences can be flagged. The [six example sentences](examples/ade_input.csv) are synthetic. [Saved demo output](examples/ade_queue.csv)

## How it works

~~~mermaid
flowchart TD
    X[Case-report text] --> P[Normalize and deduplicate]
    P --> S[Split by linked articles]
    S --> T[Fit TF-IDF and classifiers]
    S --> V[Validation articles]
    T --> V
    V --> K[Freeze model and threshold]
    K --> H[Score held-out articles]
    K --> R[Rank new review input]
~~~

1. Normalize the text and deduplicate records by article and sentence. Link articles that share identical normalized text before building the splits.
2. Fit the text vocabulary and the classifier on training groups. Compare word and character TF-IDF, logistic regression, linear SVM, NB-SVM and a two-hidden-layer MLP.
3. Select the candidate by validation average precision and set its decision cutoff by validation F1. Evaluate both decisions on held-out articles.

The labelled ADE Corpus V2 yields **20,960 deduplicated article–sentence pairs**. The holdout has **4,193 pairs from 586 articles**, with **857 positives**. [Corpus citation and pinned source files](data/ATTRIBUTION.md#adverse-drug-events)

## Results

| Model | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|
| Word TF-IDF + logistic regression | 63.6% | 72.5% | 67.8% | 73.2% |
| Word TF-IDF + linear SVM | 63.6% | 72.1% | 67.6% | 73.0% |
| **Word + character TF-IDF + linear SVM** | **64.7%** | **76.7%** | **70.2%** | **76.4%** |
| Word + character NB-SVM | 64.7% | 67.9% | 66.3% | 70.7% |
| Word + character TF-IDF + MLP | 67.3% | 69.1% | 68.2% | 72.9% |

![Reviewed and missed positives on the ADE test set](docs/assets/triage-review-outcomes.png)

The selected SVM flagged **1,016 sentences** and found **657 of 857 positives**. Its 95% article-group bootstrap interval for F1 was **67.4% to 72.8%**. The higher-precision MLP found a smaller share of positives at its validation-selected cutoff. [Ranked holdout rows](results/ade_ranked_review.csv) · [26-error audit](results/ade_error_audit.md)

The labels describe annotated drug–effect relations in one case-report corpus. The score supports reading order. Assessing clinical causality or estimating risk requires additional evidence. [Illustrated project guide](docs/medicine-safety-triage.md) · [Original illustrated guide PDF](docs/medicine-safety-triage.pdf?raw=true)

## Reproduce the benchmark

~~~bash
python -m adverse_event_triage.benchmark --out outputs/triage/benchmark
~~~

Run the project tests with `python -m unittest discover -s tests -v`. The benchmark commands download and verify the pinned corpus files. Set `--data-dir` if you already have local copies. Add `--baseline-only` to the benchmark for a run without the MLP.

| File | Role |
|---|---|
| [benchmark.py](adverse_event_triage/benchmark.py) | Corpus preparation, grouped splits, training, model selection and evaluation |
| [score.py](adverse_event_triage/score.py) | CSV input validation, rank order and review flags |
| [biomedbert.py](adverse_event_triage/biomedbert.py) | Optional transformer runner with separate output from the measured comparison |

For the optional BioMedBERT experiment, install [its additional dependencies](requirements-biomedbert.txt) and run `python -m adverse_event_triage.biomedbert --out outputs/triage/biomedbert`. Use `--checkpoint` for a local model or `--revision` to pin a model revision.
