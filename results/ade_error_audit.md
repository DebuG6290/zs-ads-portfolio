# Adverse-event triage error audit

This audit reviewed 26 test errors from the validation-selected word and character TF-IDF SVM. It samples 13 false positives and 13 false negatives at evenly spaced ranks within each error group. The labels are the published corpus annotations. The explanations are contextual readings of the individual sentences and the sample was reviewed after scoring. No label or model was changed.

## False positives

| Rank | PMID | Observed error pattern |
|---:|---:|---|
| 39 | 2743258 | A title signals a complication but leaves the event unnamed. |
| 268 | 18633310 | General toxicity warning without a named drug in the sentence. |
| 411 | 18265933 | Drug history and subsequent worsening are suggestive, but the sentence may depend on a preceding description of the attacks. |
| 503 | 2373120 | Disease progression and ventilation dominate the report. |
| 592 | 8916664 | The sentence attributes an infection to treatment-related immunosuppression but names only a broad therapy class. |
| 654 | 9517515 | The event follows treatment in the narrative and causality remains implicit. |
| 718 | 12066972 | A background statement describes previously known reactions. |
| 779 | 12546343 | A desensitization protocol is mentioned without a named reaction. |
| 831 | 7105508 | Clinical findings and testing contain adverse-event-like terms. |
| 880 | 12590235 | Multiple drug names occur in a chemical comparison without an adverse outcome. |
| 920 | 10619721 | Two medical conditions are sequenced without a drug exposure. |
| 969 | 3281932 | The treatment and event are present but the sentence leaves the cause unclear. |
| 1016 | 10447142 | A short title reads like a drug-event relation despite its corpus-negative label. |

## False negatives

| Rank | PMID | Observed error pattern |
|---:|---:|---|
| 1017 | 9634122 | Drug withdrawal produces a marker change framed as a syndrome. |
| 1072 | 16341621 | Uncommon drug and event terms occur in a brief retrospective claim. |
| 1152 | 14632592 | The event is a conditional risk in a specific subgroup. |
| 1213 | 11008259 | A rare event and drug name appear in a terse title. |
| 1297 | 15126179 | Two therapies are named during a treatment switch. |
| 1388 | 7436161 | Negation and diagnostic uncertainty obscure the one possible association. |
| 1477 | 15289139 | A long patient description places the event and exposure in separate clauses. |
| 1583 | 18784429 | The exposure and the event refer to different people in a prenatal report. |
| 1810 | 11788010 | A warning implies harm through patient susceptibility. |
| 2013 | 14723711 | The adverse event is embedded in a subtype comparison. |
| 2297 | 16116136 | An uncommon event-treatment pair appears in a short title. |
| 2659 | 10452772 | A study objective contains a historical allergy and a proposed intervention. |
| 3821 | 12086549 | A reassuring sentence also contains a mortality statement. Inspect the annotation before attributing the error to the classifier. |

Review confidence, drug attribution, event specificity, and sentence context when checking these examples. Some disagreements could reflect annotation boundaries or missing context.
