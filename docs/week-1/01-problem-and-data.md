# Lesson 1 · Who uses the model and what does it see?

**Goal:** Explain who a drug-safety literature reviewer is, what a labelled row represents and why a fair test holds out related articles. Finish by building a forecast timeline. No prior machine-learning knowledge needed.

## 1. Start in the reviewer’s chair

It’s Monday morning. A safety reviewer has a batch of papers to read. One passage says a patient developed a rash **after** starting a medicine. The next says a patient already had a rash **before** starting. Both contain the word “rash.” A person needs to check whose rash it was, the sequence of events, what the author claims, and which cases deserve closer assessment.

**Pharmacovigilance** is the work of detecting, assessing and helping prevent problems related to medicines. A literature reviewer searches for potential findings in published material, reads the surrounding context and records or escalates cases under the team’s process. Literature is one source of safety information. The model in this project helps order the reading list. The person still assesses the full evidence. [EMA medical literature monitoring](https://www.ema.europa.eu/en/human-regulatory-overview/post-authorisation/pharmacovigilance-post-authorisation/medical-literature-monitoring)

![Articles into a queue for human review](figures/workflow.svg)

| Fictional passage | What the reviewer notices |
|---|---|
| “A rash appeared two days after treatment began.” | The sequence prompts a closer read. It does not establish cause by itself. |
| “The rash was present before treatment.” | Exposure and event have a different order. The wider case may still matter. |
| “No rash occurred after treatment.” | A search for “rash” matches it. Negation changes the meaning. |
| “The team compared two formulations.” | Here the sentence is about the study’s design. There may be separate findings elsewhere. |

**Three jobs.** Classification estimates which label fits each row. Ranking puts rows in an order useful to a reviewer. Case assessment interprets what was reported and what additional evidence is needed. A single technical project can help with the first two while supporting the human workflow for the third.

## 2. Turn prose into a labelled table

The **grain** is what one row represents. Here it’s **one normalised sentence paired with its PubMed article ID**. A **feature** will be an input to the model. The **label** is the training answer. The ADE Corpus V2 assigns a positive row when its source annotated at least one drug–adverse-effect relation in the sentence. The source’s negative-sentence file supplies the 0s. The 0s can still contain symptoms or drug names. [Gurulingappa et al., original corpus paper](https://pubmed.ncbi.nlm.nih.gov/22554702/)

| Article ID | Fictional sentence | Label | What it teaches |
|---|---|---:|---|
| 101 | Rash appeared after treatment. | 1 | A positive teaching example. |
| 101 | Blood pressure was recorded. | 0 | Another row from the same article. |
| 204 | Rash appeared before treatment. | 0 | Similar words, different meaning. |
| 305 | Rash appeared after treatment. | 1 | Same wording as 101, different article. |
| 305 | Nausea and itching appeared after the medicine. | 1 | Two effect annotations can refer to one sentence. |

**Normalise** by case-folding and collapsing repeated spaces. **Deduplicate** on the article plus normalised sentence. If two effect annotations refer to the last example, it is still one model row. The project drops keys whose source labels disagree. It retains rows from two different articles even when their text matches, then links those articles for splitting.

The actual raw files contained **23,516 records**. After combining relations and negative rows at the intended grain, there were **20,960 article–sentence pairs** from **2,972 articles**. There were **4,272** positives. Those four counts refer to different things. [Pinned program](../../projects/adverse_event_triage/benchmark.py) · [Measured counts](../../results/ade_metrics.json)

## 3. Give it a fair exam

Imagine a student sees exactly the same practice question during study and on the test. A high test score gives you less evidence about new questions. **Leakage** happens when a model or evaluator gets information it would lack in the real decision setting.

![Keep linked articles together in a split](figures/split.svg)

If A and B share a sentence, keep them together. If B also shares a different sentence with C, all three share a group. Moving one row across the boundary to balance classes would break the rule. The portfolio uses five **grouped, stratified folds** with a fixed seed. Grouping keeps linked material together. Stratification tries to balance label prevalence subject to those groups. Three folds train, one validates and one tests.

| Partition | Portfolio rows | Positives | Allowed role |
|---|---:|---:|---|
| Train | 12,577 | 2,562 | Learn vocabulary, term frequencies, weights and intercept. |
| Validation | 4,190 | 853 | Compare candidates, tune settings and select the operating cutoff. |
| Test | 4,193 | 857 | Measure the chosen recipe on held-out article groups. |

**Another subtle leak:** computing the vocabulary and document frequencies over all the sentences first. Even if the classifier sees only training labels, its representation saw held-out text. Fit the preprocessing on train. Transform the other partitions with those frozen choices. Exact-overlap checks protect this test. Near-duplicates, new journals and different populations still need investigation.

## 4. Contrast the forecasting decision

In NHS forecasting, a planning analyst wants to estimate future dispensed item volume. One **item** is a product occurrence on a dispensed prescription. The same person can generate multiple items. In the national view a row is a **medicine-month**. The regional view is a **board-month** for a source-defined combined group. Actual packs, patient counts or revenue need their own measurement. [NHSBSA field definitions](https://opendata.nhsbsa.net/dataset/english-prescribing-dataset-epd-with-snomed-code)

![May to August forecast timeline](figures/clock.svg)

**May is the origin**, the decision date. **August is the target**, the month to predict. Under the simulated two-month publication lag, **March is the cutoff**, the latest observed count visible in May. If March was 1,000 items, the last-available baseline predicts 1,000 in August. If August actually comes in at 1,180, that baseline misses by 180 items. April’s final number is in the dataset today, but would have been unavailable for that May decision under the assumed lag.

## 5. Pause and test yourself

1. How many model rows come from two positive relation records under the same article and normalised sentence? What if identical text is in another article?
2. A and B share text and B and C share another sentence. D is independent. Which articles must stay together? Where is IDF fitted?
3. Issue a three-month forecast in January with a two-month release delay. Which month is your target and which is your cutoff?
4. Explain the safety project in four lines. Name the decision owner, row, label and rubric for a useful queue.

**Answers.** (1) One row for the first article, a separate pair for another article and a group link between them. (2) Group A, B and C. D can be assigned separately. Learn IDF on train. (3) Target April, cutoff November of the previous year. (4) A reviewer needs to choose what to read first. Rank article–sentence pairs using the annotated relation label. Measure how many positives are found at a fixed workload and have the person inspect source context.


[Week 1 contents](README.md)
