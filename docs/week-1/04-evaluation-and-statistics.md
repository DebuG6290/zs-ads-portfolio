# Lesson 4 · How do you know the model works?

**Goal:** Interpret a confusion matrix, move an operating threshold, calculate average precision and use grouped uncertainty. Learn what the top-500 result would mean for a reviewer.

## 1. Read one result four ways

![Four ways a held-out passage can be counted](figures/confusion.svg)

| Quantity | Calculation at the saved cutoff | Ask it this way |
|---|---|---|
| **Precision** | 657/(657+359) = **64.7%** | Of flagged rows, what share are positive? |
| **Recall** | 657/(657+200) = **76.7%** | Of the positive rows, what share were flagged? |
| **F1** | 2×657/(2×657+359+200) = **70.2%** | What is the harmonic mean of precision and recall? |
| **Review share** | 1,016/4,193 = **24.2%** | How much of the test material entered the early-review queue? |

There are 4,193 held-out sentences with 857 positives and 3,336 negatives. If the model always predicted negative, accuracy would be **79.6%** and every relevant sentence would be outside the queue. Tie the metric to the analyst’s job. A high number has to explain a real decision.

**Teach it back:** 657 is the numerator of both precision and recall. For precision start at the *queue*, with 1,016. For recall start at the *relevant material*, with 857.

## 2. Move the cutoff on a toy batch

| Rank | Score | Label | Rank | Score | Label |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.92 | 1 | 5 | 0.48 | 1 |
| 2 | 0.83 | 0 | 6 | 0.32 | 0 |
| 3 | 0.71 | 1 | 7 | 0.20 | 1 |
| 4 | 0.60 | 0 | 8 | 0.10 | 0 |

At a cutoff of **0.70**, ranks 1–3 enter. TP 2, FP 1, FN 2, TN 3. Precision 2/3, recall 2/4 and F1 4/7. At **0.48**, the first five enter. TP 3, FP 2, FN 1, TN 2. Precision 3/5, recall 3/4 and F1 6/9. When queue size grows under the same ranking, recall cannot decrease. Precision can move up or down depending on whether additions are positive.

A fixed cutoff allows the queue length to vary. A **fixed top K** suits a reading budget. Define a stable tie-breaker for equal scores. A threshold or budget chosen using test labels needs a fresh holdout to support a prospective claim.

### Evaluate the whole ranking with average precision

Positives in the toy batch appear at ranks **1, 3, 5, 7**. Precision when each enters is 1, 2/3, 3/5 and 4/7. Each recovers ¼ of the positives. **AP = (1 + 2/3 + 3/5 + 4/7)/4 ≈ 0.710**. If they were the first four, AP would be 1. Standard AP handles tied scores with threshold groups and weights precision by recall increments. A trapezoidal PR area uses a different interpolation. [scikit-learn average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)

A precision–recall curve describes the trade-off as you expand the queue. A ROC curve plots true-positive rate versus false-positive rate. When there are many negatives, a small false-positive rate can still mean many unnecessary reads. **Calibration** checks probability levels against observed frequencies and answers a different question from ranking. The portfolio SVM achieved **74.8% validation AP** and **76.4% test AP**. F1 of 70.2% describes the chosen operating cutoff.

## 3. Change real review capacity

![Relevant held-out passages recovered at different review budgets](figures/budget.svg)

| First K rows | Relevant found | Precision@K | Recall@K | Relevant outside |
|---:|---:|---:|---:|---:|
| 100 | 94 | 94.0% | 11.0% | 763 |
| 250 | 222 | 88.8% | 25.9% | 635 |
| **500** | **412** | **82.4%** | **48.1%** | **445** |
| 750 | 558 | 74.4% | 65.1% | 299 |
| 1,016 | 657 | 64.7% | 76.7% | 200 |
| 1,049 | 667 | 63.6% | 77.8% | 190 |
| 4,193 | 857 | 20.4% | 100.0% | 0 |

Taking the first 500 finds 412 positives, includes 88 negative-labelled rows and leaves 445 positives outside. Recall divides by all 857 positives, no matter how many rows you read. Moving to 750 finds 146 more positives for 250 additional reads. The original cutoff happened to flag 1,016 rows in this archive. A future batch can have a different queue length at the same cutoff. [Frozen predictions](../../results/ade_ranked_review.csv)

## 4. Conditional probability and base rates

Suppose 5% of 1,000 passages are positive. The model flags 80% of positives and 10% of negatives. Of 50 positives, it flags **40**. Of 950 negatives it flags **95**. There are 135 flags, so precision = 40/135 ≈ **29.6%**. At 20% prevalence with those same conditional rates, count 160 true flags and 80 false flags. Precision rises to **66.7%**. This is Bayes by counting. It also explains why transferring from an annotated corpus to a new literature stream can change precision even if the conditional error rates are similar.

- **Joint probability:** both positive and flagged, 40/1,000 in the first toy example.
- **Conditional probability:** positive among flagged, 40/135. Flagged among positive, 40/50.
- **Independence:** knowing one event would leave the other’s probability unchanged. It does change in this example.
- **Sampling:** a 0/1 label can be Bernoulli. Under independent trials and a fixed rate, a positive count can be binomial. Rows from a shared article can violate independence.

## 5. Estimate uncertainty at the right grain

A **population** is the set you want to generalise to. Your held-out papers are a **sample** of it. **Standard deviation** measures spread among observations. **Standard error** measures how a statistic would vary from sample to sample under its assumptions. Suppose times have SD 6 minutes. With 36 independent sessions the mean’s estimated SE is 6/sqrt(36) = **1 minute**. With 144 it is **0.5 minutes**. Individual sessions can still vary by about 6 minutes.

The law of large numbers describes averages settling near their underlying mean under appropriate conditions. The central limit theorem explains when a sample mean can look approximately normal even if individual measurements are skewed. A confidence-interval method aims to cover an unknown quantity at its stated long-run rate. The representativeness of the sample still matters. [OpenIntro Statistics](https://www.openintro.org/book/os/)

### Bootstrap whole linked groups

| Fictional article group | TP | FP | FN |
|---|---:|---:|---:|
| A | 3 | 0 | 1 |
| B | 0 | 2 | 1 |
| C | 1 | 1 | 0 |

Original F1 = 8/13 ≈ 0.615. A draw with replacement of **A, A, C** gives TP 7, FP 1, FN 2 and F1 14/17 ≈ 0.824. A draw of **B, B, C** gives TP 1, FP 5, FN 2 and F1 2/9 ≈ 0.222. You keep sentences from each group together. Refitting is outside this particular held-out uncertainty calculation.

![Two draws of linked test groups with replacement](figures/resample.svg)

The real interval uses 2,000 resamples of linked test groups, recomputes F1 and takes its middle 95% range. It gave **67.4%–72.8%** on the benchmark. The method addresses related sentences within the test. A new data source needs representative new evidence. A paired comparison of two models would resample the same groups for both and compute the difference under each draw.

## 6. Pause and test yourself

1. Of 80 flagged sentences, 60 are relevant. There are 200 rows and 75 positives. Compute TP, FP, FN, TN, precision, recall and F1.
2. Swap ranks 1 and 2 in the toy AP example. What is the effect?
3. At 5% prevalence and 80% sensitivity, lower FPR to 2%. What is precision?
4. Resample A, B, B from the group table. Compute F1.
5. Tell a client two things they gain and lose at a 500-read limit.

**Answers.** (1) 60, 20, 15, 105. Precision 75%, recall 80%, F1 120/155 ≈ 77.4%. (2) The first positive contributes 1/2 instead of 1, so AP falls by 0.125 to about 0.585. (3) 40/(40+19) ≈ 67.8%. (4) TP 3, FP 4, FN 3. F1 = 6/13 ≈ 46.2%. (5) Reads roughly 12% of the file and yields 82.4% precision, while 445 known positives lie outside the first pass. Propose an audit and assess new sources.


[Week 1 contents](README.md)
