# Finding possible medicine side effects in published reports

A beginner’s guide to drug-safety literature triage

[Download the original portfolio edition](medicine-safety-triage.pdf?raw=true). The commands on this page use the standalone project layout.

Imagine it is Monday morning and a safety analyst has a pile of medical articles to read. One author describes a rash after a medicine was started. Another describes a rash the patient already had. Both sentences contain the word *rash*. The analyst needs a way to find the passages worth opening first, while keeping the article available to check what actually happened.

**What we built.** A Python program takes one sentence per row, gives each sentence a score and returns a ranked reading list. We trained it using sentences that researchers had already labelled. A human reads the original context and decides what to do with a finding.

**What happened in the experiment.** On 4,193 previously held-out sentences, the model flagged 1,016. Inside that queue were 657 of the 857 relevant sentences. The other 200 relevant sentences explain why the rest of the list still matters.

![Of 857 relevant sentences, 657 were flagged and 200 were missed. Of 1,016 flagged sentences, 657 were relevant and 359 were other.](assets/triage-review-outcomes.png)

### Choose where to start

| If you want to understand… | Start here |
|---|---|
| Who does this job and why | [The safety analyst’s day](#case) and [the labelled data](#data) |
| How the machine learns | [The fair test](#split), [words to numbers](#score) and [the five models](#models) |
| What the numbers mean for a person | [The results](#results), [six new sentences](#queue) and [the errors](#errors) |
| How to reproduce or explain the work | [Run it](#run), [tools and sources](#tools) and [interview practice](#interview) |

*Hinglish mein* “Bahut saari research padhni hai. Model batata hai pehle kaunsi line dekhein. Us line ka matlab aur agla step analyst decide karta hai.”

<a id="case"></a>
## 1. The safety analyst’s day

**Who is a drug-safety analyst?** A person who helps a medicine safety team find, record and assess reports of possible harm. A literature reviewer might open a medical paper, identify the medicine, symptom and sequence of events, then pass a plausible case for assessment. *Pharmacovigilance* is the broader work of detecting, assessing, understanding and preventing problems related to medicines. Published medical literature is one of its information sources. [WHO overview](https://www.who.int/teams/regulation-prequalification/regulation-and-safety/pharmacovigilance) · [EMA literature monitoring](https://www.ema.europa.eu/en/human-regulatory-overview/post-authorisation/pharmacovigilance-post-authorisation/medical-literature-monitoring)

**Why is the job needed?** People continue to use medicines after approval, in many circumstances. A medical case report is a clinician’s description of what happened to one or more people. It may capture something worth investigating. A reviewer needs to decide whether a particular passage describes a possible adverse event, gives unrelated background or needs more context.

**A fictional case.** Riya starts medicine A on Monday. A rash appears on Wednesday. An analyst would look up when it began, whether another medicine was started and what the author actually reported. The timing gives the analyst a reason to read further. Establishing a cause needs other evidence. The model’s job ends at prioritising the reading.

```mermaid
flowchart TD
    A["Case-report sentences"] --> B["Score and rank"]
    B --> C["Flagged for early review"]
    B --> D["Remaining ranked list"]
    C --> E["Analyst opens full article"]
    D --> F["Available for further review"]
```

**Use case.** In a shadow pilot, a team could use the ranking alongside its existing review procedure and compare how soon reviewers reach relevant passages. The repository implements the scoring and the queue. The human review steps above describe the proposed setting.

<a id="data"></a>
## 2. Where the labels come from

**What kind of AI is this?** Artificial intelligence is the broad field. Machine learning (ML) is one part of it, where a program learns patterns from examples. Natural language processing (NLP) means working with human language. This project is an NLP *classifier*. It scores text for a yes-or-no label.

**What is supervised learning?** Think of marking practice papers with an answer key. Researchers supply examples and their known answers. A program learns regularities in those examples and is then asked to score new ones. Here the input is a sentence and the answer, called a *label*, is 1 or 0.

| Term | Meaning in this project |
|---|---|
| Corpus | A collection of text. ADE Corpus V2 contains annotated medical case-report literature. ADE stands for adverse drug event in this guide. |
| PMID | PubMed’s article identifier. Several sentences can belong to the same article. |
| Positive, label 1 | The source annotated at least one drug–adverse-effect relation in the sentence. |
| Negative, label 0 | The sentence came from the corpus’s negative-sentence file. It may still mention a medicine, disease or symptom. |
| Unit of prediction | One normalised sentence paired with its source article. The output is one score for that sentence. |

**Why clean the data?** A single sentence can describe two effects and therefore have two positive relation records. Counting that sentence twice would give its wording extra influence. The loader reads `DRUG-AE.rel` and `ADE-NEG.txt`, normalises case and whitespace, groups by article ID and sentence, collapses repeated records and keeps keys with one unambiguous label. It verifies the two files against their pinned Git blob hashes first.

**A miniature example.** Suppose an article says, “The patient reported nausea and itching after medicine A.” The source could store a medicine–nausea relation and a medicine–itching relation. Our classification table would keep one positive sentence. The program learns to flag the sentence. It does not return the individual medicine–effect pairs.

**Scale.** The two input files supplied 23,516 raw relation and negative records. The final table contained 20,960 article–sentence pairs from 2,972 articles. The three data partitions contained 4,272 positive sentences in total. [Original corpus paper](https://pubmed.ncbi.nlm.nih.gov/22554702/) · [Pinned source files and format](https://github.com/trunghlt/AdverseDrugReaction/tree/2851af96e26050cf551a2e1f716ff861f7b1059b/ADE-Corpus-V2) · [Project data notes](../data/ATTRIBUTION.md)

<a id="split"></a>
## 3. How we kept the exam fair

If a model sees one sentence from an article during training and a nearly identical one from the same article during testing, it gets an easier exam. **Data leakage** means information from the evaluation material has slipped into the earlier work. A reader cares about performance on the next unfamiliar paper.

**The rule.** Every article stays together. If two articles contain the same normalised sentence, they also stay together. This link extends through chains of articles. For example, if A shares a sentence with B and B shares another with C, all three go to the same partition. Code checks for both overlapping article IDs and exact normalised sentences afterwards.

```mermaid
flowchart TD
    A["Articles linked by repeated text"] --> B["Five grouped folds"]
    B --> C["Train on three folds"]
    B --> D["Validate on one fold"]
    B --> E["Test on one fold"]
    C --> F["Learn text features and weights"]
    D --> G["Choose model and cutoff"]
    E --> H["Measure final performance"]
```

| Partition | Sentences | Articles | Positives | What it was allowed to do |
|---|---:|---:|---:|---|
| Train | 12,577 | 1,794 | 2,562 | Teach vocabulary and model parameters |
| Validation | 4,190 | 592 | 853 | Choose model, score cutoff and neural checkpoint |
| Test | 4,193 | 586 | 857 | Evaluate those frozen choices on held-out articles |

**How it works in code.** `StratifiedGroupKFold` makes five groups of folds while trying to keep similar positive rates. A fixed seed of 42 makes the partition repeatable. The vocabulary and text frequencies are fitted only on training sentences. The test reflects one corpus and one grouped split. Other journals or different writing styles would require a fresh evaluation. [Splitter and overlap checks](../adverse_event_triage/benchmark.py) · [Recorded partition counts](../results/ade_metrics.json)

<a id="score"></a>
## 4. How a sentence becomes a score

Take the invented phrase **“rash after treatment.”** A computer needs numeric inputs. The program creates a long list of possible textual clues and represents a sentence by the clues it contains. Most slots are empty in any one sentence. Storing only the nonzero slots is called a *sparse representation*.

| Step | What happens to the example | Why it helps |
|---|---|---|
| Word units | Single words include `rash` and `after`. Two-word pairs include `rash after` and `after treatment`. | Pairs preserve a little local word order. |
| Character units | `rash` contains `ras`, `ash` and `rash`. The second text encoder also takes within-word fragments of 3 to 5 characters, including word-boundary padding. | Words can share useful fragments even when the exact spelling or ending differs. |
| Weighting | TF-IDF gives terms more weight when they occur in this sentence and appear in fewer training sentences. | Common terms alone give little information about which sentences deserve review. |
| Scoring | A linear support vector machine (SVM) multiplies each feature value by a learned weight, adds them and adds an intercept. | The resulting score lets an analyst sort thousands of sentences. |

**TF-IDF in numbers.** The name means *term frequency–inverse document frequency*. Imagine 100 training sentences. A term seen in five earns a smoothed inverse-document-frequency weight of about 3.82. A term seen in 80 earns about 1.22. These are teaching values from `1 + ln((1 + 100)/(1 + document_frequency))`. The actual encoder also dampens repeated occurrences and normalises each word or character vector before combining the two.

**How does the SVM learn?** Start with labelled examples. The model adjusts weights to put positives on one side of a boundary and negatives on the other, favouring a margin between the groups while allowing some errors. During training a mistake on the less common class gets more weight. The validation examples determine the operating cutoff. An SVM score such as +1.52 indicates which side of the learned boundary a sentence is on and how strongly the model ranks it. It has no percentage scale. [Feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html) · [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html) · [Project implementation](../adverse_event_triage/benchmark.py)

<a id="models"></a>
## 5. Five models and two separate choices

| Candidate | What it tries | Precision | Recall | F1 | AP |
|---|---|---:|---:|---:|---:|
| Word TF-IDF + logistic regression | Combine word clues and learn how strongly they favour a positive label | 63.6% | 72.5% | 67.8% | 73.2% |
| Word TF-IDF + linear SVM | Learn a margin using words and word pairs | 63.6% | 72.1% | 67.6% | 73.0% |
| Word + character TF-IDF + SVM | Add spelling fragments to the margin model | 64.7% | 76.7% | 70.2% | 76.4% |
| Word + character NB-SVM | Upweight clues that occur relatively more in one class, then fit a linear SVM | 64.7% | 67.9% | 66.3% | 70.7% |
| Word + character TF-IDF + MLP | Pass the text features through two layers of learned combinations | 67.3% | 69.1% | 68.2% | 72.9% |

All table values are from the test split. **Precision** asks how many flagged items were relevant. **Recall** asks how many relevant items were found. **F1** balances the two. **Average precision (AP)** summarises precision as additional positives are recovered down the ranking. A strong first page of the queue matters even before a cutoff is picked.

1. **Choose which model to use.** The word-and-character SVM had the highest *validation* AP, 74.8%. The comparison with the word-only SVM shows what changed when character features were included. The neural model gave a cleaner flagged set but captured fewer positives at its chosen cutoff.
2. **Choose when to flag a row.** For each model, sweep the possible cutoffs on validation and take the one with the highest F1. For the chosen SVM that cutoff was −0.15826, giving 68.2% validation F1. Freeze it, then open the test results.

**Decode the names.** In NB-SVM, NB means naïve Bayes. Its role here is to compare a clue’s frequency in the two classes before the SVM learns its weights. MLP means *multilayer perceptron*, a neural network in which one layer combines outputs from the previous layer.

**What was actually trained?** The selected SVM uses `C=1`, balanced class weights, word units appearing in at least two training documents and character units in at least three. The MLP uses 96 then 32 hidden units, tests validation AP after each training pass and keeps the best checkpoint. An optional BiomedBERT runner exists. The published comparison contains the five trained models in the table. [Recorded metrics](../results/ade_metrics.json) · [NB-SVM method](https://aclanthology.org/P12-2018/) · [Optional transformer runner](../adverse_event_triage/biomedbert.py)

<a id="results"></a>
## 6. Read the results as a safety reviewer

Start with the counts. Imagine placing each test sentence in a box according to its corpus label and whether it appeared in the early-review queue.

| Corpus answer | Flagged for early review | Below the cutoff | Total |
|---|---:|---:|---:|
| Relevant | 657 true positives | 200 false negatives | 857 |
| Other | 359 false positives | 2,977 true negatives | 3,336 |
| Total | 1,016 | 3,177 | 4,193 |

| Measure | Arithmetic | Meaning for the reader |
|---|---|---|
| Precision | 657 ÷ 1,016 = **64.7%** | Roughly 65 of each 100 flagged sentences matched a positive annotation. |
| Recall | 657 ÷ 857 = **76.7%** | The list recovered about 77 of every 100 relevant sentences. |
| F1 | 2 × 657 ÷ (2 × 657 + 359 + 200) = **70.2%** | A single score that falls if either precision or recall falls. |
| Share flagged | 1,016 ÷ 4,193 = **24.2%** | This is the share of sentences sent to early review. Actual minutes saved were never measured. |
| Fixed reading budget | Top 1,049 rows found 667 ÷ 857 = **77.8%** | Reading the top quarter is a different rule from applying the F1 cutoff. |

**Why plain accuracy would be misleading.** A rule that labelled every sentence negative would get 3,336 of 4,193 right, about 79.6% accuracy. It would send zero relevant sentences to a reviewer. That is why this experiment measures the contents of the queue and what it misses.

**How uncertain is F1?** The code repeatedly resamples held-out article groups, keeping related sentences together, then recomputes F1. The middle 95% of 2,000 resamples ran from **67.4% to 72.8%**. This describes sampling variation within this benchmark. A new hospital, journal or reporting channel could differ for other reasons. [Metric calculations and bootstrap](../adverse_event_triage/benchmark.py) · [Results](../results/ade_metrics.json) · [Ranked holdout evidence](../results/ade_ranked_review.csv)

<a id="queue"></a>
## 7. Follow six new sentences through the queue

The repository ships six **fictional demonstration sentences**. Their model scores below are real outputs from the saved run. The benchmark metrics on the previous section come from a separate set of labelled articles.

| Rank | ID | Sentence, shortened here | SVM score | Early review |
|---:|---|---|---:|---|
| 1 | example-01 | A patient developed a rash two days after starting amoxicillin. | +1.524 | Yes |
| 2 | example-06 | Dizziness followed a change in medication. | +0.067 | Yes |
| 3 | example-04 | A participant reported nausea shortly after beginning medication. | −0.066 | Yes |
| 4 | example-02 | Participants completed a baseline questionnaire. | −1.262 | No |
| 5 | example-03 | Symptoms were present before the first treatment. | −1.705 | No |
| 6 | example-05 | Researchers compared two formulations. | −2.582 | No |

**Why did a negative score reach the queue?** The cutoff is −0.15826. The third score, −0.066, is above it. The code sorts every row from highest to lowest, flags rows meeting the cutoff and applies the requested review limit. If the limit were two, the third row would keep rank three and its flag would switch off. A limit of ten on this same example would still flag only three.

**What does the analyst see?** The output CSV contains the original ID, rank, decision score and review flag. Joining the ID back to the input retrieves the original text. In a real workflow, a source link would let a reviewer open the surrounding article. The supplied command expects individual sentences to have already been collected.

**Two ways to use the output.** A literature reviewer can read the higher-scoring passages first. A quality lead can sample lower-scoring passages and check what the prioritisation overlooks. The six examples illustrate the mechanics. Their scores say nothing about how risky a medicine is to a patient. [Exact input](../examples/ade_input.csv) · [Exact output](../examples/ade_queue.csv) · [Scorer](../adverse_event_triage/score.py)

**A real benchmark row looks different.** Holdout rank 1 was PMID 8430717, score +2.488, label 1 and queue flag 1. A hash identifies its sentence in the published CSV. The six IDs above belong only to the new-input demonstration. [Holdout row evidence](../results/ade_ranked_review.csv)

<a id="errors"></a>
## 8. Learn from the sentences it got wrong

The audit inspected 26 errors after the model had been scored. It chose 13 false positives and 13 false negatives at evenly spaced ranks within each error group. The descriptions below paraphrase the audit. The sample reveals mechanisms worth investigating. Its sampling design cannot estimate how often each type of mistake occurs.

| Observed example | What went wrong | What a reviewer would check |
|---|---|---|
| **Rank 718**, PMID **12066972** | A general background statement about known reactions entered the queue. | Is there an event reported for a specific patient in this article? |
| **Rank 880**, PMID **12590235** | A chemical comparison included several medicine names. The sentence was corpus-negative. | Is an unwanted outcome actually described? |
| **Rank 1,388**, PMID **7436161** | Negation and diagnostic uncertainty obscured a possible association. A corpus-positive sentence fell below the cutoff. | Which clause is negated and which association remains possible? |
| **Rank 1,477**, PMID **15289139** | Exposure and outcome were far apart in a long description. | Read the complete sentence and its neighbours. |

**What the examples have in common.** Short fragments capture local wording well. They struggle when the answer depends on timing, the person affected, a long-distance relationship or another sentence. Finding a relevant passage is also a different task from measuring whether a drug changes the risk of an event. The corpus has no population denominator for such a calculation.

**How a team could test its practical value.** Keep existing reviews in place. Compare time to the first reviewer-confirmed finding with and without the ranked list, audit a sample outside the queue, and track missed cases and reviewer agreement. A team prioritising coverage could choose a different cutoff on a representative validation sample and measure the extra reading burden. The current evidence covers sentence ranking. Throughput, compliance outcomes and clinical effects would each require separate measurement. [Complete error audit](../results/ade_error_audit.md) · [Article-level benchmark evidence](../results/ade_ranked_review.csv)

<a id="run"></a>
## 9. Reproduce the benchmark or score a CSV

Open the repository while signed into a GitHub account with access. Use **Code → Download ZIP**, extract the folder, and open a terminal in the folder containing `requirements.txt`. A terminal is the window where you type commands. Install Python 3.12 first. Git is needed for the full shared test suite. You can also inspect the saved metrics and example queue directly on GitHub. [Project and evaluated code revision](https://github.com/DebuG6290/zs-ads-portfolio/tree/caec684a7a533a4492323c9fd47f9508c7e3983c)

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m adverse_event_triage.benchmark --out outputs/ade-benchmark
python -m adverse_event_triage.score --input examples/ade_input.csv --review-limit 3 --out outputs/ade_queue.csv
```

| After the command | What to open or verify |
|---|---|
| Benchmark | `outputs/ade-benchmark/ade_metrics.json` contains the splits, candidate results, selected model and validation history. Look for 4,193 test rows, 657 true positives and 200 false negatives. |
| Benchmark | `outputs/ade-benchmark/ade_ranked_review.csv` contains rank, PMID, sentence hash, label, score and queue flag. Add `--include-text` to the benchmark if the local review needs the source text. |
| New CSV scorer | `outputs/ade_queue.csv` contains all six demo ranks. Exactly three rows have a review flag of 1. Compare it with the checked-in example. |

**Bring your own input.** Create a UTF-8 CSV with columns `id,text`, one nonempty sentence and one unique nonblank ID per row. Quote text cells containing commas. Replace `examples/ade_input.csv` with your path. The scorer fits the chosen model on the training partition and resets the threshold on validation each run. Consequently it also needs access to the corpus.

**Offline run.** Put the exact pinned `ADE-NEG.txt` and `DRUG-AE.rel` in the same folder and pass `--data-dir path/to/folder` to either module. Here `path/to/folder` stands for your local folder path. The default uses the pinned online mirror. A hash error means the bytes differ, including possible changes in line endings. Download the raw originals. For a faster benchmark, `--baseline-only` skips the MLP. To reproduce the full comparison, run the command shown above. [Setup and versions](../requirements.txt) · [Data hashes](../data/ATTRIBUTION.md) · [Example files](../examples/ade_input.csv)

<a id="tools"></a>
## 10. Tools, terms and sources

| Tool or format | What it is | What it did here |
|---|---|---|
| Python 3.12 | A programming language | Runs loading, training, scoring and command-line workflows. |
| scikit-learn 1.8.0 | A Python machine-learning library | Builds text features, grouped folds, classifiers and precision–recall calculations. Its pipeline fits the same transformations used when scoring new text. |
| NumPy 2.3.5 | A library for arrays of numbers | Sorts scores, counts errors and resamples article groups. |
| `csv`, `json`, `hashlib` | Python’s built-in table, structured-data and fingerprint tools | Read inputs, save results and verify corpus bytes or identify sentences. |
| Git and GitHub | A version tracker and a repository host | Keep the scripts, pinned source references, results and tests together. |
| `unittest` | Python’s built-in testing framework | Checks the article grouping, queue counts, threshold and capacity logic, distinct IDs and NB-SVM weighting. |

**Follow the implementation.** Begin with `read_corpus` and `split_data`, then `mixed_tfidf`, `make_triage_model`, `pick_threshold` and `score_model`. For incoming text, follow `read_input`, `score_input` and `build_queue`. [Training code](../adverse_event_triage/benchmark.py) · [New-input scoring](../adverse_event_triage/score.py) · [Benchmark tests](../tests/test_adverse_event_triage.py) · [Workflow tests](../tests/test_adverse_event_triage.py)

### Go deeper

- **The job.** WHO explains pharmacovigilance and the European Medicines Agency describes how published literature contributes to safety monitoring. [WHO](https://www.who.int/teams/regulation-prequalification/regulation-and-safety/pharmacovigilance) · [EMA](https://www.ema.europa.eu/en/human-regulatory-overview/post-authorisation/pharmacovigilance-post-authorisation/medical-literature-monitoring)
- **The labels.** Gurulingappa and colleagues describe how the case-report corpus was developed. The pinned files show the annotation format that this project turns into sentence labels. [2012 paper](https://pubmed.ncbi.nlm.nih.gov/22554702/) · [Source snapshot](https://github.com/trunghlt/AdverseDrugReaction/tree/2851af96e26050cf551a2e1f716ff861f7b1059b/ADE-Corpus-V2)
- **The algorithms.** Read scikit-learn’s text-feature overview and average-precision definition, then Wang and Manning for the log-count weighting behind the NB-SVM comparison. [Text features](https://scikit-learn.org/stable/modules/feature_extraction.html) · [Average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) · [NB-SVM paper](https://aclanthology.org/P12-2018/)

<a id="interview"></a>
## 11. Practise explaining the project

**“Why did you choose this problem?”** Published reports can contain possible adverse events. A human still has to read them. Prioritising which passages to open first gives a clear task, an identifiable user and a result we can measure against expert-labelled sentences.

**“What did you implement?”** A reproducible training and evaluation pipeline and a separate scorer for a fresh CSV. The pipeline groups related articles, learns word and character features, compares five candidate models and fixes the review cutoff on validation. The scorer returns a ranked list with IDs that a reviewer can trace back to the input.

**“What did you learn from adding complexity?”** The character features raised test F1 from 67.6% for the word-only SVM to 70.2% for the combined SVM. The neural model reached 67.3% precision and 69.1% recall. The preferred tradeoff depends on how costly a missed finding is and how much review capacity exists.

**“What would you tell a drug-safety lead?”** On the benchmark, reading the flagged 1,016 sentences first surfaced 657 relevant ones. Another 200 relevant sentences were outside that queue. Before changing a live review procedure, I would test this on the team’s own literature, log reviewer-confirmed findings and time the work.

**Try this without looking.** A candidate model flags 80 of 200 sentences. Sixty flagged sentences are relevant and there are 75 relevant sentences in total. What are precision, recall and the share sent for review?

**Answer.** Precision is 60/80 = 75%. Recall is 60/75 = 80%. The review share is 80/200 = 40%. Fifteen relevant sentences were missed. Those four numbers describe the analyst’s workload and exposure to misses more clearly than a single score.

*Interview memory cue* “Pehle analyst ki problem. Phir labels kahaan se aaye. Phir model ko fair exam kaise diya. Last mein, 1,016 padhe toh 657 mile aur 200 baahar reh gaye.” [Benchmark evidence](../results/ade_metrics.json)
