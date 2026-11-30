# Lesson 5 · Work the real data in pandas and SQL

**Goal:** Open the archived holdout, confirm the row grain, reproduce the results, and explain why a join or a wrong denominator can change an answer.

## 1. Meet the file

The companion lab contains the exact archived ranking from the portfolio. It gives you **4,193 ranked article–sentence pairs** with observed corpus labels. Full article text is not in the archive. The article IDs and normalised-text fingerprints help audit the dataset. [Source ranking](../../results/ade_ranked_review.csv)

| Field | What it represents | How to check it |
|---|---|---|
| rank | Saved review order | Unique and consecutive from 1. Use it for stable ties. |
| pmid | PubMed article ID | Read as text. Find 586 distinct IDs. |
| sentence_sha256 | Fingerprint of normalised sentence text | Exact matches share a fingerprint. Pair it with PMID for row uniqueness. |
| label | Ground-truth annotation for the benchmark | Binary values. Sum to get 857 positives. |
| score | SVM decision score | Finite, sorted descending. Ties can occur in the saved file. |
| queued | Output flag at the validation cutoff | Binary. Sum to get the 1,016 flagged rows. |

**Audit the grain before scoring.** The file has **4,181 distinct sentence fingerprints**. Four appear in more than one article. Deduplicating by fingerprint alone would discard valid article–sentence pairs. Deduplicating by PMID alone would remove other sentences from the same paper. Check uniqueness of **(pmid, sentence_sha256)** and rank, then inspect nulls and valid values.

## 2. Open it with pandas

A DataFrame is a table. A **Boolean mask** gives a true/false value for each row. Build one mask for the true label and one for the model’s decision. Intersect them to count outcomes. Run this from the extracted lab directory.

~~~python
import pandas as pd

df = pd.read_csv("data/ade_ranked_review.csv",
                 dtype={"pmid": "string"})
assert not df.duplicated(["pmid", "sentence_sha256"]).any()
ranked = df.sort_values("rank")

pos = ranked["label"].eq(1)
flag = ranked["queued"].eq(1)

tp = int((pos & flag).sum())
fp = int((~pos & flag).sum())
fn = int((pos & ~flag).sum())
tn = int((~pos & ~flag).sum())
print(tp, fp, fn, tn)             # 657 359 200 2977

top = ranked.head(500)
found = int(top["label"].sum())
all_positives = int(pos.sum())
print(found, found/len(top), found/all_positives)
# 412, 0.824, approximately 0.48075
~~~

The ampersand means both conditions hold. Tilde reverses a mask. Sum the true values to count rows. Use all positives for recall. **Sort before taking the top 500.** Reading the first 500 from a shuffled table answers a different question. Saved rank also resolves ties in the exported precision.

## 3. Ask the same question in SQLite

SQL describes rows and calculations. The lab’s Python script loads a local in-memory table called `ade`. It needs no database server. A **common table expression** (CTE) names an intermediate result. Here `top_k` is the first 500 and `totals` is an independent summary of all positives.

~~~sql
WITH top_k AS (
    SELECT rank, label
    FROM ade
    ORDER BY rank
    LIMIT 500
), totals AS (
    SELECT SUM(label) AS all_positive FROM ade
)
SELECT COUNT(*) AS reviewed,
       SUM(top_k.label) AS relevant,
       1.0 * SUM(top_k.label) / NULLIF(COUNT(*), 0)
           AS precision_at_k,
       1.0 * SUM(top_k.label) / NULLIF(MAX(all_positive), 0)
           AS recall_at_k
FROM top_k
CROSS JOIN totals;
~~~

Read the query in stages. `ORDER BY` and `LIMIT` select the ranked rows. `SUM(label)` counts positives because labels are 0 or 1. `CROSS JOIN totals` adds one shared number to every selected row. `MAX(all_positive)` keeps that number once when aggregating. The multiplying 1.0 makes the division fractional in SQLite. `NULLIF` yields a missing ratio if the denominator is zero.

### Windows preserve rows

`SUM(label) OVER (ORDER BY rank ROWS UNBOUNDED PRECEDING)` adds a cumulative count without collapsing the rows. Compute the window over the full table in a CTE, then report ranks 250, 500 and 750. Filtering to three ranks before the window throws away the other passages from the running totals.

## 4. Check a join before trusting it

![A many-to-one premise fails when the lookup repeats](figures/join.svg)

Suppose ranks 1 and 2 share PMID 101 and rank 3 belongs to PMID 204. Article 101 has two topic tags and 204 has one. Joining the three passages to the topic records by PMID returns **five rows**. If labels are [1, 0, 1], the joined rows sum to three positives even though the original table had two.

- To retain the original grain, aggregate tags to one right-hand row per article and join using pandas `validate="many_to_one"`.
- To do topic analysis, keep one row per passage–topic combination. Count distinct passage keys if the question is about the number of passages.
- Use a left join to keep passages whose metadata is missing. In a historical forecast, select the latest eligible metadata version **as of the origin** before joining.

## 5. Explain the two numbers a forecasting analyst needs

Toy actuals [100, 300] and predictions [90, 330] yield signed errors [−10, +30]. **WAPE** is (10+30)/(100+300) = **10%**, the size of the misses relative to actual items. **Signed bias** is (−10+30)/400 = **+5%**, or 5% net overforecasting. Strong over- and underforecasts can cancel in signed bias. With zero total actual volume, the ratios are undefined. Report counts or mean absolute error instead.

## 6. Do a sixty-second readout

1. Rerun with K = 250 and K = 750. How many extra positives do 500 more reads find?
2. Why would using the sum of the filtered labels for your recall denominator make each nonempty positive result appear to have 100% recall?
3. What facts can you infer from the columns? What fields would you need to judge journal-level quality or minutes saved?

**Answers.** (1) 222 versus 558, a gain of **336**. (2) Both numerator and denominator would then count top-K positives. (3) You know the benchmark’s targets, flags and test performance at different costs. Journal metadata, reviewer labels and timed sessions would support separate questions.


[Week 1 contents](README.md)
