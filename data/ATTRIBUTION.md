# Data attribution and snapshots

## Adverse drug events

Gurulingappa et al., “Development of a benchmark corpus to support the automatic extraction of drug-related adverse effects from medical case reports,” Journal of Biomedical Informatics (2012). ADE Corpus V2 is downloaded from the linked public snapshot. Its article text is supplied through that source. [Original dataset paper](https://pubmed.ncbi.nlm.nih.gov/22554702/) · [Pinned ADE mirror](https://github.com/trunghlt/AdverseDrugReaction/tree/2851af96e26050cf551a2e1f716ff861f7b1059b/ADE-Corpus-V2)

| Source file | Git blob SHA |
|---|---|
| ADE-NEG.txt | 3e5c4756443667b2d9d233d284558673c9d9597f |
| DRUG-AE.rel | 012c897439e25d92dde23b636d49a9d1bc284642 |

## NHS prescription items

- **GLP-1 receptor agonist prescribing in England, monthly.** PharmaInsight, September 2026. NHS Business Services Authority underlying data. Contains public sector information licensed under the Open Government Licence v3.0. Source scope is community-dispensed items recorded in primary-care prescribing. [Dataset and pinned snapshot](https://pharmainsight.co.uk/datasets/glp1-receptor-agonist-prescribing)
- **Most prescribed medicines in England, by month.** PharmaInsight, September 2026. NHS Business Services Authority underlying data. Contains public sector information licensed under the Open Government Licence v3.0. The supplementary file filters the pinned source to dapagliflozin (BNF 0601023AG). [Dataset and pinned snapshot](https://pharmainsight.co.uk/datasets/most-prescribed-medicines-england)
- **Publication timing.** The evaluation simulates two months of release delay. [NHSBSA dataset metadata](https://opendata.nhsbsa.net/dataset/english-prescribing-data-epd)

| File | SHA-256 |
|---|---|
| nhs_glp1_2026-09.csv | d12f3e9172908d8460a56b91afd743a01e402cc4f1b599dcea324122e889b35a |
| nhs_dapagliflozin_2026-09.csv | 65d49eef3f7ebb436fcfc7495cf2f9e3742a4511203d6e33e7daaf905ed221af |
| Unfiltered national source CSV | 41b297e5a67235bf4875fbc144f652fbfb4cbd0ca420a9e79b547db07cfe2175 |

## DocSync retrieval

Public Markdown and bounded source-code diffs come from the HTTPX and Starlette projects. Attribution notices are reproduced in the two license files. The benchmark fixture records the full commit and parent hashes, verified documentation Git blob hashes, query diffs, gold section IDs, and the reason for each label. Case labels were assigned from the matching upstream documentation changes. [HTTPX](https://github.com/encode/httpx) · [Starlette](https://github.com/Kludex/starlette) · [DocSync](https://github.com/DebuG6290/ai-docsync)

| File | SHA-256 |
|---|---|
| docsync_benchmark.json.gz | bac50579a15f820a2d086cf4e127dc3614e47bff7b1050a6de70e80c2b8bcdc7 |
