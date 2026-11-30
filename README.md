# ZS Advanced Data Science Portfolio

Three applied projects by Devansh Goyal, each with its own implementation, README and benchmark. Two use life sciences data. The third tests retrieval for documentation review.

| Project | What it does | Benchmark result |
|---|---|---|
| **[Adverse-Event Literature Triage](projects/adverse_event_triage/README.md)** | Ranks sentences from published case reports for review. | **70.2% F1 · 76.7% recall** on 4,193 held-out sentences. |
| **[NHS Prescription-Volume Forecasting](projects/nhs_prescription_forecasting/README.md)** | Forecasts monthly prescription items using the data available at each planning date. | **17.92% to 15.31% three-month WAPE** for four medicines nationally. |
| **[DocSync Retrieval](projects/docsync_retrieval/README.md)** | Ranks Markdown sections that may need review after a Python code change. | **57.1% Recall@5 · 76.8% Recall@10** with BM25 on 14 pinned changes. |

## Run locally

Use Python 3.12 and Git. Run the commands in each project README from the repository root.

~~~bash
git clone https://github.com/DebuG6290/zs-ads-portfolio.git
cd zs-ads-portfolio
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
~~~

The project READMEs link to the exact inputs, example outputs and reviewable artifacts. [Data sources and snapshot hashes](data/ATTRIBUTION.md) · [Benchmark results](results/)

## Learning material

- [Illustrated guide to adverse-event triage](docs/medicine-safety-triage.md)
- [Illustrated guide to prescription forecasting](docs/prescription-volume-forecasting.md)
- [Week 1 learning workbook and practice lab](docs/week-1/README.md)
