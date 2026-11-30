# ZS Advanced Data Science · Week 1

**Learning workbook for Devansh Goyal**

Start in a drug-safety reviewer’s chair. One sentence says a rash began **after** a medicine, another says **before**, and a third says **no rash**. Follow those clues into features, an SVM score, a queue and a fair comparison. Then use a planning case to see how forecast timing changes the task.

![Articles into a queue and human review](figures/workflow.svg)

[Download the printable workbook](ZS_ADS_Week_1_Learning_Workbook.pdf?raw=true) · [Download the practice lab](ZS_ADS_Week_1_Practice_Lab.zip?raw=true)

## Study plan

Allow about two hours per session. Spend 30 minutes reading, 60 on the worked examples, and 30 explaining what you did aloud. Numbers marked as portfolio results come from archived predictions. Treat the miniature passages and experiment as teaching examples.

| Session | Learn and practise | Exit question |
|---|---|---|
| [1 · Who uses the model?](01-problem-and-data.md) | User, grain, labels, grouped splits and forecast availability. | What makes a reasonable held-out exam for a new literature batch? |
| [2 · How does a model train?](02-maths-and-training.md) | Features, linear regression, residuals, one gradient step, sigmoid and penalties. | Why does subtracting a negative slope raise the weight? |
| [3 · How does the model read text?](03-text-models.md) | N-grams, TF-IDF, sparse representation, margin loss and Naïve Bayes. | How can a negative score enter the reviewer’s queue? |
| [4 · How well did it work?](04-evaluation-and-statistics.md) | Precision, recall, F1, AP, base rates and grouped bootstrap. | What does a 500-sentence reading cap change? |
| [5 · Work the real data](05-python-and-sql.md) | pandas, SQL windows, top K and join grain using 4,193 archived rows. | Why count the denominator before filtering? |
| [6 · Test the workflow](06-experiment-and-interview.md) | Randomisation, an illustrative paired result and interview practice. | What would you do if the queue sped up review and missed more positives? |

## Run the lab

1. Download and extract the ZIP. Keep its data folder with the files.
2. For a terminal-only replay, run `python replay.py`. It requires Python 3.10+ and uses its standard library and in-memory SQLite.
3. For the guided route, open `week1_practice.ipynb` in Jupyter or VS Code. Install the requirements listed in the lab README if needed.
4. Check that the first 500 contain **412** positives and the full set contains **857**. Say “412 of 500” when describing precision and “412 of 857” for recall.

The [full ZS syllabus](https://chatgpt.com/library?file_id=libfile_8e0cb26687e08191abeb7cbd76188e6f&account_id=personal) gives the next three weeks. The [drug-safety](../medicine-safety-triage.md) and [NHS forecast](../prescription-volume-forecasting.md) guides cover the two projects end to end.
