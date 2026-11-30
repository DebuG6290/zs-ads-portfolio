# Lesson 6 · Test the reviewer workflow and defend it in the interview

**Goal:** Design a credible pilot, work through a paired estimate and interval, and tell the story in plain English. Finish with a mini-interview.

## 1. Ask a causal question

A reviewer says, “The benchmark caught 657 positives, so the queue will save us time.” The benchmark counts findings in a fixed archive. Reviewers may spend very different amounts of time opening articles and verifying findings. A **pilot** tests what changes when people receive the queue.

![Compare the existing and ranked workflows](figures/pilot.svg)

| Design choice | Example |
|---|---|
| **Treatment and control** | Model-ranked order versus existing order. Both groups can open all assigned material. |
| **Assignment** | Randomise comparable analyst sessions or batches. Block by reviewer experience or predefined article difficulty if useful. |
| **Primary outcome** | Minutes to first verified relevant passage on reference-positive batches. Set an analysis rule for no-find sessions, such as capping at 15 minutes and reporting no-find rate. |
| **Coverage guardrail** | Fraction of independently adjudicated positives found within the same time or passage budget. Define whether the analysis pools counts or averages sessions. |
| **Operations** | Run a shadow comparison while existing review continues. Use consistent reference labels and log departures from the assigned workflow. |

**Randomisation and confounding.** If veteran reviewers use the model and new reviewers serve as the control, experience may account for an observed speed difference. Assignment by chance helps balance influences on average. Blocking pairs or groups comparable units before assignment. Ensure repeated reviewers do not see the same case twice, and account for repeated-session dependence in the analysis.

## 2. Write the analysis before the pilot

**Estimand** means the effect you intend to estimate, such as mean minutes saved on representative eligible batches. **Power** is the probability of detecting a specified effect under the design assumptions. **Type I error** is finding an effect when the null is true. **Type II error** is missing a specified real effect. Choose the smallest saving that justifies a workflow change.

With a paired-difference SD of six minutes, target two minutes, 5% two-sided significance and 80% power, a rough normal-approximation sample size is ((1.96 + 0.84) × 6/2)² ≈ **70.6**, or 71 independent pairs. A smaller target needs more observations. Repeated readers, dropout and a separate coverage requirement all affect the design.

**Common traps.** Comparing last week with this week can confuse source mix and analyst experience with treatment. Dropping no-find sessions can make a fast, incomplete process look great. Looking at many subgroup results and presenting only the best can inflate false discoveries. Define eligibility, randomisation, metrics, cutoffs and main comparisons before seeing results.

## 3. Work a fictional time result

| Pair | Existing order (min) | Ranked order (min) | Saving |
|---:|---:|---:|---:|
| 1 | 12 | 8 | 4 |
| 2 | 15 | 12 | 3 |
| 3 | 9 | 8 | 1 |
| 4 | 14 | 10 | 4 |
| 5 | 11 | 10 | 1 |
| 6 | 13 | 10 | 3 |

Average the paired differences. The mean is 16/6 = **2.67 minutes saved**. The average control time is 12.33 minutes, so the example’s relative saving is about 21.6%. Sample SD of the differences is about 1.37 minutes. Estimated SE is 1.37/sqrt(6) ≈ 0.56 minutes. With a t multiplier of about 2.571 (five degrees of freedom), the illustrative **95% interval is [1.23, 4.10] minutes saved**, using full-precision inputs. With just six pairs, the paired-t calculation assumes independent pairs and works best with approximately normal differences.

**Read the result carefully.** The point estimate is greater than two minutes. The interval includes benefits below two minutes. A **p-value** is the chance of a statistic at least as extreme under the null and model assumptions. A small p-value about no effect does not establish the benefit is large enough for rollout. [OpenIntro Statistics](https://www.openintro.org/book/os/)

## 4. Interpret a conflicting guardrail

In a separate fictional coverage result, the existing workflow found 86 of 100 gold positives. Ranked order found 78 of 100. That is an **eight-percentage-point drop**. It triggers the trial’s hypothetical five-point investigation rule. Check uncertainty, source composition, adherence and which findings were missed. A revised queue or secondary audit would need its own test. Where you need to establish that coverage loss stays below a margin, predefine the margin and use a suitable confidence bound. The portfolio numbers are offline estimates for ranking, with workflow outcomes left to a pilot.

## 5. Practise saying it aloud

**90-second answer**

> A literature reviewer wants to open relevant passages first. We framed this as sentence-level ranking. Each row was a normalised sentence paired with its article. Labels came from an annotated case-report corpus. We kept related articles together so the final test didn’t repeat training papers or exact normalised text.
>
> We compared word TF-IDF and several other pipelines. The word-and-character linear SVM ranked best on validation, and we chose the review cutoff on validation. On 4,193 held-out rows it flagged 1,016 and caught 657 of 857 positives, about 64.7% precision and 76.7% recall.
>
> At a budget of 500 it caught 412 positives. I would show that trade-off to the reviewer lead, then propose a shadow pilot to check whether the queue helps people reach verified passages sooner while maintaining coverage.

Use the language that reflects what you personally did and can demonstrate. Run the lab yourself. In a five-minute follow-up, be ready to compute a toy score, sketch the split, explain the interval and propose a pilot rule.

| If they ask… | Answer using… |
|---|---|
| “Why SVM?” | Sparse text, a linear margin, same-split alternatives and measured trade-offs. |
| “Why was a negative score queued?” | The selected cutoff is lower than that score. Zero is the default boundary. |
| “How much time would we save?” | A pilot with one primary time outcome and an independently measured coverage guardrail. |
| “What about the forecast project?” | A count target, realistic release cutoff, last-available baseline, and errors in item terms. |

## 6. Take the mini-interview without notes

1. Define the user, row, label and action.
2. Draw A–B–C links and explain where to fit IDF.
3. Why is the April count unavailable for a May decision with a two-month lag?
4. Work one gradient update with x = 2, y = 5, w = 1 and rate 0.10.
5. Compute smooth IDF when a term appears in two out of three training sentences.
6. Explain why −0.066 clears −0.158 and why it is a score.
7. At top 500 with 412 hits out of 857 positives and 4,193 rows, give all four confusion counts.
8. Describe why resampling groups changes the uncertainty estimate.
9. What two totals does a query for Recall@500 need?
10. What do you do when time improves and coverage falls eight points?

**Answer key.** (1) The reviewer ranks text pairs by predicted corpus relevance and checks source context. (2) All three linked articles stay together. Fit vocabulary and IDF on train. (3) May sees only March and earlier under the assumption. (4) Gradient −6, new w **1.6**. (5) **1 + ln(4/3) ≈ 1.288**. (6) It exceeds the cutoff and carries no direct probability scale. (7) TP **412**, FP **88**, FN **445**, TN **3,248**. (8) Related sentences move together in a bootstrap draw. (9) Hits in the first 500 and all positives in the test. (10) Compare against the guardrail. Investigate from the original source, then evaluate a revised rule.

**Score it.** Give one point for getting the mechanism right and one for explaining the decision or limitation. Aim for **16/20** before starting Week 2.


[Week 1 contents](README.md)
