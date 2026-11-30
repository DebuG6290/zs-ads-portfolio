# Lesson 3 · How a computer turns words into a decision

**Goal:** Explain tokenisation, compute TF-IDF by hand, score one input with a linear SVM and compare with Naïve Bayes. Finish with the actual model settings and results.

## 1. Count words, then keep some local order

**Tokenisation** breaks a string into units. A **unigram** is a single one. A **bigram** is a pair of adjacent units. The plain bag-of-words representation counts single words and loses order. “Rash after treatment” and “Rash before treatment” share two of three terms. Using bigrams adds distinct evidence such as “rash after” and “rash before.” The negative “no rash after treatment” contributes “no rash” even though it shares “rash after.” Timing and negation are why a keyword match alone can be incomplete.

| ID | Toy training text | Label | Word bigrams |
|---|---|---:|---|
| A | rash after treatment | 1 | rash after, after treatment |
| B | rash before treatment | 0 | rash before, before treatment |
| C | no rash after treatment | 0 | no rash, rash after, after treatment |

With **character n-grams**, “rash” yields fragments such as “ras,” “ash” and “rash.” Padded fragments can capture a little word boundary information. Spelling variants may share part of a word. A fragment such as “ash” can also occur in an unrelated word. The empirical question is whether combining words and characters helps on new articles.

## 2. Work a TF-IDF vector slowly

**Term frequency (TF)** starts with a term’s count within one sentence. **Document frequency (DF)** counts how many training sentences contain it at least once. **Inverse document frequency (IDF)** gives rarer terms more weight. In smooth IDF, add 1 to both counts inside the logarithm.

**Smooth IDF = 1 + ln((1 + number of training sentences) ÷ (1 + document frequency)).**

| Term | DF in A, B, C | Smooth IDF | Count in A | Raw weight for A |
|---|---:|---:|---:|---:|
| after | 2 | 1 + ln(4/3) = 1.288 | 1 | 1.288 |
| before | 1 | 1 + ln(4/2) = 1.693 | 0 | 0 |
| no | 1 | 1.693 | 0 | 0 |
| rash | 3 | 1.000 | 1 | 1.000 |
| treatment | 3 | 1.000 | 1 | 1.000 |

The vector for A before normalising is [1.288, 0, 0, 1, 1]. Its length is sqrt(1.288² + 1² + 1²) ≈ **1.913**. Divide each entry by that length. The unit-length vector is about **[0.673, 0, 0, 0.523, 0.523]**. A high IDF says a term is rarer in the training corpus. Whether it points toward a positive label comes from the classifier’s learned weights. [scikit-learn text feature guide](https://scikit-learn.org/stable/modules/feature_extraction.html)

### Fit once, reuse on new rows

- **Fit:** learn vocabulary and document frequencies from train. The classifier then learns weights and intercept from the features and labels.
- **Transform:** turn validation, test or new text into the same feature columns. If “fever” was never a fitted word, a test sentence does not create a new column. A known character fragment can still contribute.
- **Scale:** store the values and positions of nonzero features. At 100,000 rows and 50,000 features, a dense array of four-byte numbers would need 20 GB before overhead. At 120 nonzeros per row, sparse storage needs about 12 million values, plus indices and row pointers.
- **Portfolio settings:** word unigrams and bigrams with minimum DF 2, and padded within-word character lengths 3–5 with minimum DF 3. Both use sublinear TF of 1 + ln(count) for nonzero counts and separate L2 normalisation before concatenation. [Implementation](../../projects/adverse_event_triage/benchmark.py)

## 3. Learn a linear SVM

A linear **support vector machine** fits a separating boundary. For the score z = w·x + b, z = 0 marks the default boundary. In this derivation write labels as y = +1 or −1. A row is on the correct side when yz is positive. A correctly sided point with yz below 1 can still incur a penalty because it is inside the margin.

**Hinge loss = max(0, 1 − yz). Squared hinge loss squares that value.**

Use [0.6, 0.8] as inputs, [1.2, −0.5] as weights and −0.2 as b. The score is **0.12**. For a positive row, hinge is 0.88 and squared hinge is **0.7744**. For a negative row with the same score, hinge is 1.12 and squared hinge is **1.2544**.

![The learned boundary and the review cutoff](figures/margin.svg)

The SVM balances small coefficients with penalty for margin violations. **C** controls the relative importance of that penalty. Balanced class weights give a training error from the rarer class more influence. The portfolio uses linear SVM with C = 1 and squared hinge. The **review cutoff** is a separate operating decision selected on validation. At a cutoff of about −0.158, score −0.066 enters the queue. The score is above the review cutoff and below zero. It has no direct probability interpretation. [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)

## 4. Compare Naïve Bayes and NB-SVM

A **prior** is the class rate before seeing the clues. A **likelihood** describes the clues given a class. In a toy example, let each prior be 0.50. In the positive class P(rash present) = 0.75 and P(after present) = 0.75. In the negative class the values are 0.50 and 0.25. The naïve assumption treats these selected features as independent **conditional on the class**.

| Class | Prior × likelihood of both clues |
|---|---:|
| Positive | 0.50 × 0.75 × 0.75 = 0.28125 |
| Negative | 0.50 × 0.50 × 0.25 = 0.06250 |

Normalise the two scores. Positive posterior ≈ **0.28125 ÷ 0.34375 = 81.8%** under the toy assumptions. “Rash” and “rash after” are related features, so the conditional-independence assumption can produce overconfidence. Bernoulli NB uses presence/absence. Multinomial NB uses counts. Smoothing avoids zero estimates for unseen clues. Working in logs avoids multiplying many tiny probabilities.

**NB-SVM** reweights binary n-grams with smoothed per-class log-count ratios and then trains an SVM. TF-IDF uses frequency by document. NB-SVM explicitly uses the labels while constructing weights. [Wang and Manning, NB-SVM](https://aclanthology.org/P12-2018/)

## 5. Read the measured comparison

| Candidate | Validation AP | Held-out precision | Held-out recall | Held-out F1 |
|---|---:|---:|---:|---:|
| Word TF-IDF + logistic regression | 70.0% | 63.6% | 72.5% | 67.8% |
| Word TF-IDF + linear SVM | 71.0% | 63.6% | 72.1% | 67.6% |
| **Word + character TF-IDF + SVM** | **74.8%** | **64.7%** | **76.7%** | **70.2%** |
| Word + character NB-SVM | 69.9% | 64.7% | 67.9% | 66.3% |
| Word + character TF-IDF + two-layer MLP | 71.6% | 67.3% | 69.1% | 68.2% |

The portfolio chose the model by **validation average precision** and chose its queue cutoff by **validation F1**. The MLP produced a cleaner shortlist at its cutoff and missed more positives. On this split adding character features to the TF-IDF SVM improved F1 by about 2.6 percentage points. BiomedBERT was an optional runner outside the measured comparison. [Recorded benchmark metrics](../../results/ade_metrics.json)

## 6. Pause and test yourself

1. Compute the IDF for a term appearing once in three training sentences. Can that tell you whether the term is associated with a positive label?
2. A new sentence scores −0.066. When does it enter the queue if the original cutoff is −0.158?
3. Which might reorder the ranks, increasing C and refitting or moving the cutoff?
4. In the Bayes example change the prior of a positive label to 0.20. What is the posterior?

**Answers.** (1) 1 + ln(2) = 1.693. It measures rarity. (2) It enters because −0.066 exceeds −0.158. (3) Refitting can change order. A cutoff acts on fixed predictions. (4) Positive score 0.1125 and negative score 0.1000 give **52.9%**.


[Week 1 contents](README.md)
