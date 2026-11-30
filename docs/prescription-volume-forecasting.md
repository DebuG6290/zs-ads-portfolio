# Forecasting NHS prescription volumes

A beginner’s guide to predicting monthly dispensed prescription items

[Download the original portfolio edition](prescription-volume-forecasting.pdf?raw=true). The commands on this page use the standalone project layout.

It is May and a planning analyst is preparing an August demand review. A spreadsheet shows the monthly number of prescription items for a medicine. The newest figure the analyst can use in this project is March. What estimate should go into the August discussion, and how would anyone know whether the method was any good?

**What we built.** A Python backtest recreates historical planning decisions for four medicines in England and, separately, for a combined medicine group in 30 regional boards. A backtest means pretending to stand at an earlier date, making a prediction from what was available then, and checking it against what happened later.

**What happened.** On the national three-month task, repeating the last available volume gave 17.92% weighted absolute percentage error. A rule that picked methods using earlier months reached 15.31%. At regional level, that same selection strategy increased error. Understanding both results is part of understanding the project.

![Three-month WAPE for last available, all-LightGBM and per-series selection was 17.92%, 15.42% and 15.31% nationally, and 17.47%, 16.20% and 22.41% regionally. Lower is better.](assets/forecast-holdout-wape.png)

### Choose where to start

| If you want to understand… | Start here |
|---|---|
| Who needs a forecast and what is being counted | [The planning decision](#job) and [the data](#data) |
| How a forecast is made | [The calendar](#calendar), [the four methods](#models) and [the learning process](#train) |
| Which method worked and why it matters | [Model selection](#policy), [the scorecard](#scores) and [two real forecasts](#cases) |
| How to apply, reproduce or present the work | [Uses and limits](#use), [run it](#run), [tools and sources](#tools) and [interview practice](#interview) |

*Hinglish mein* “May mein August ka andaaza lagana hai. March tak ke numbers mile hain. Purani dates par bhi isi rule se andaaza lagao, phir dekho kitna galat hua.”

<a id="job"></a>
## 1. What decision does a planner make?

**Who uses a forecast?** A demand-planning analyst estimates upcoming activity so procurement, patient-service operations or commercial teams can prepare. A planning meeting might ask, “Is the volume likely to remain near last month’s level? Which region warrants a closer look?” A forecast is one input to that discussion. Turning it into an order needs pack sizes, stock on hand, lead times and other local information.

**What is the NHS?** The National Health Service is the UK’s publicly funded health system. This project uses England prescribing aggregates. An *Integrated Care Board* (ICB) is an NHS body associated with planning services for a local population. In the data it supplies a geographical unit for a time series. A *time series* is simply a sequence of values ordered by date. [NHSBSA dataset and fields](https://opendata.nhsbsa.net/dataset/english-prescribing-dataset-epd-with-snomed-code)

**Where does ML fit?** Machine learning means learning patterns from past examples. Here the answer is a number, so the learning task is called *regression*. The computer learns from earlier monthly volumes and estimates a later volume. Several simple arithmetic or statistical methods provide reference forecasts for comparison.

**What exactly is one item?** An item is an occurrence of a product on a prescription that was dispensed. Imagine one form with two separate product lines, one for 28 tablets and another for 56 tablets. That contributes two items and covers 84 tablets. The same person could generate several items or return in a later month. Only item counts enter our forecasts. [NHSBSA release guidance and worked definition](https://nhsbsa-opendata.s3-eu-west-2.amazonaws.com/English%20Prescribing%20Dataset%20Release%20Guidance%20v002.pdf)

| Planning question | A row in the experiment means |
|---|---|
| How many semaglutide items will be dispensed nationally in August? | One medicine, one month, England. The other national series are liraglutide, tirzepatide and dapagliflozin. |
| What combined volume will a regional board see in August? | One ICB, one month, the source’s combined semaglutide, liraglutide and tirzepatide group. Dapagliflozin is present only in the national supplement. |
| How many patients, packs or pounds of sales does this represent? | The target measures item counts. Converting to patients, physical quantities or revenue would need additional data. |

<a id="data"></a>
## 2. From public records to usable time series

**Where do the numbers come from?** The repository bundles two September 2026 PharmaInsight CSV snapshots derived from NHS Business Services Authority data. One contains national and regional records for the source-defined three-medicine group. The second supplies national dapagliflozin rows from the source’s most-prescribed-medicines product. The analysis reads these versioned files. [Three-medicine source](https://pharmainsight.co.uk/datasets/glp1-receptor-agonist-prescribing) · [Supplement source](https://pharmainsight.co.uk/datasets/most-prescribed-medicines-england) · [Attribution and SHA-256 fingerprints](../data/ATTRIBUTION.md)

| Field | How to read it |
|---|---|
| `month` | Calendar month. January 2021 appears as `2021-01`. |
| `area_type`, `area_code` | National or ICB series, and the board’s identifier when applicable. |
| `bnf_chemical_substance_code` | A British National Formulary identifier used to distinguish medicines. Dapagliflozin is `0601023AG`. |
| `items` | The recorded monthly volume. In the supplement, January 2021 dapagliflozin has 114,630 items. |
| `net_ingredient_cost_gbp` | A cost field supplied by the source. The prediction pipeline uses the item column. |

**What checks were performed?** The main file has 2,365 rows and spans January 2021 to September 2026. The loader checks its counts for missing or negative values, checks the expected national chemical codes and rejects duplicate medicine-month or identified board-month observations. For 53 overlapping months, the full source’s regional total matched the sum for the three national medicines.

**Why only 30 boards?** The source contains 48 distinct nonmissing board codes over time. The regional benchmark retains the 30 with a continuous monthly record from May 2022 through September 2026. Otherwise a board-code change could look like a sudden change in demand. The 30 selected boards form a subset. Reconciliation used *all* released regional rows before this filter. [Loading and validation logic](../nhs_prescription_forecasting/backtest.py) · [Saved data checks](../results/forecast_metrics.json)

<a id="calendar"></a>
## 3. The calendar is part of the model

A planner needs three dates. The **target** is the month to predict. The **origin** is the month the planning decision is made. The **cutoff** is the latest observation the simulation lets the planner use. The *horizon* counts from origin to target. The benchmark assumes a fixed two-month release delay.

| Forecast for August 2026 | Origin | Latest visible count | Months from visible count to target |
|---|---|---|---:|
| One-month horizon | July 2026 | May 2026 | 3 |
| Three-month horizon | May 2026 | March 2026 | 5 |

```mermaid
flowchart TD
    A["Target August 2026"] --> B["Decide in July"]
    A --> C["Decide in May"]
    B --> D["May is latest visible"]
    C --> E["March is latest visible"]
    D --> F["One-month planning horizon"]
    E --> G["Three-month planning horizon"]
```

**Why does this matter?** In May, April has already happened. Under the assumed delay, its recorded total has yet to reach the planner. Giving the computer April or July data for this decision would leak information from the future. Even the previous outcomes used to train the model must have been published by the cutoff.

**The calendar used for evaluation.** December 2024 through May 2025 supplied six validation target months for selecting methods. October 2025 through September 2026 supplied twelve final test target months. For the first three-month test target, October 2025, the decision month was July and the cutoff was May 2025. When testing later target months, newly available observations could legitimately enter model fitting. The model-selection rule remained frozen.

**Assumption to remember.** The experiment applies the same release delay to every month of a fixed archived snapshot. It reconstructs a plausible decision calendar. Verifying precisely what a planner saw on a particular day would require dated historical releases and revision records. [Date and eligibility rules](../nhs_prescription_forecasting/backtest.py) · [Availability guard](../nhs_prescription_forecasting/policy.py)

<a id="models"></a>
## 4. Four ways to make a forecast

| Method | Plain-English rule | Why give it a chance? |
|---|---|---|
| Last available | Repeat the last published count. If March had 1,000 items, forecast 1,000. | A stable series gives a simple rule a fair chance to win. |
| Same month last year | For August, repeat the previous August. | Recurring seasonal patterns may make the same calendar month informative. |
| Damped Holt–Winters | Estimate the current level and direction, gradually soften the trend, and use a 12-month seasonal pattern when enough history exists. | Helps test whether smooth trends and calendar effects explain the series. |
| LightGBM | Learn small decision trees that combine recent changes, volatility and season. Each tree helps correct errors left by earlier ones. | The model can learn different responses to stable, fast-growing or volatile patterns. |

**A tree, from zero.** LightGBM stands for *Light Gradient Boosting Machine*. Imagine a rule asking, “Did the recent three-month average grow faster than the previous three?” A yes might lead to a higher forecast. A second question might then ask whether the series is unusually volatile. A *decision tree* splits past observations with questions like these. *Gradient boosting* adds small trees in succession to improve earlier predictions. These questions are a teaching example. The fitted trees learn their own splits. [LightGBM’s method](https://lightgbm.readthedocs.io/en/stable/Features.html)

**Why predict change?** A medicine dispensing 1,000 items and another dispensing 100,000 can both grow by 10%. The implementation learns change on a log scale relative to the most recent published count. In an illustrative example, a last count of 1,000 and a predicted log change of +0.10 give `(1,000 + 1) × exp(0.10) − 1`, about **1,105 items**. The added one lets the formula work at zero.

**What the statistical model actually does.** The project implements its own log-count Holt–Winters filter. With at least 24 observations it includes a yearly seasonal component. With shorter eligible histories it uses level and damped trend. SciPy fits the parameters by minimising past squared residuals within bounds. [All four implementations](../nhs_prescription_forecasting/backtest.py)

<a id="train"></a>
## 5. How LightGBM was trained

**A feature is a clue available at decision time.** The code starts with a medicine’s or board’s uninterrupted monthly history through its cutoff. It translates that history and the target month into ten numerical features. Each row also has an observed future count that can later serve as its training answer.

| Features given to the trees | What each tells the model |
|---|---|
| Latest log item count | The current scale of the series. |
| Four differences from the latest log count | Changes relative to 1, 2, 5 and 11 monthly steps before the latest observation. These are the exact offsets used in the code. |
| Recent three-month average minus the previous three-month average | Whether the short-term level has risen or fallen. |
| Standard deviation over the latest 3 and 12 log counts | How uneven the recent and longer histories have been. |
| Sine and cosine of the target calendar month | A repeating calendar position that places December next to January. |

**The training procedure.** Build one candidate example for each series, target date and horizon. Require 18 consecutive months ending at the cutoff and the previous year’s target-month value. If history contains a gap, only the sequence after the last gap counts. At a given forecast origin, train only on examples from the same scope whose outcome month is at or before that cutoff. Require at least 16 eligible training rows.

**Why pool histories?** One medicine provides relatively few monthly examples. The model learns from multiple national medicines together, or from multiple board histories together. It builds separate fits for each scope, horizon and evaluated target date. Medicine and board identifiers are used to group records. The ten numeric inputs come from the series’ observed behaviour and the calendar.

**Technical settings.** The training answer is `log(1 + target) − log(1 + last_known)`. The fitted regressor uses 100 trees, maximum depth 3, up to 7 leaves, at least 12 observations per leaf, learning rate 0.04, L2 regularisation 1 and random seed 42. The predicted log level is bounded to [0, 20] and converted back to item units. The saved forecasts can be fractional because they are estimates of volume. [Feature and training code](../nhs_prescription_forecasting/backtest.py) · [Row-level predictions](../results/forecast_predictions.csv)

<a id="policy"></a>
## 6. How we chose a method for each series

A **policy** here is a rule for choosing the forecast to use. It is possible for one medicine to favour the simple last-count method while another benefits from the trees. We tested that idea using only earlier validation outcomes.

```mermaid
flowchart TD
    A["Earlier validation forecasts"] --> B["Best method for this scope"]
    A --> C{"Four usable months for this series?"}
    C -->|Yes| D["Choose lowest series WAPE"]
    C -->|No| E["Use scope fallback"]
    B --> E
    D --> F["Freeze choice for test year"]
    E --> F
```

**Three comparisons.** *All-LightGBM* always takes the tree forecast. *Scope winner* chooses one method for every national series or every regional series at a given horizon. *Per-series winner* chooses for an individual medicine or board at that horizon when it has four or more qualifying validation months. All choices minimise validation WAPE, the ratio of total absolute error to total volume. Where no qualifying individual result exists, use the scope winner. The policy script checks that every candidate faced the same targets and that validation outcomes were available before testing began.

| National medicine | Frozen three-month choice | Why it received that choice |
|---|---|---|
| Semaglutide | Last available | Best individual validation WAPE over six months |
| Liraglutide | Last available | Best individual validation WAPE over six months |
| Dapagliflozin | LightGBM | Best individual validation WAPE over six months |
| Tirzepatide | LightGBM | Insufficient individual validation history, so the national fallback applied |

For the one-month horizon all four national series received the last-available method, including the fallback. A choice made before October 2025 can lose during the following year. That is precisely what the held-out period tests. [Recorded assignments](../results/forecast_policy_assignments.csv) · [Selection code](../nhs_prescription_forecasting/policy.py)

<a id="scores"></a>
## 7. What the scorecard means

**Absolute error** is the size of a miss in either direction. **WAPE**, weighted absolute percentage error, is total absolute error divided by total actual items. Lower is better. Imagine two months with actual volumes of 100 and 300 and estimates of 90 and 330. The misses are 10 and 30, so WAPE is 40/400 = **10%**. Signed bias accounts for direction. Here (−10 + 30)/400 = **+5%**. A positive value indicates net overforecasting.

| Held-out scope | Horizon | Last available | All-LightGBM | Scope winner | Per-series winner |
|---|---:|---:|---:|---:|---:|
| England, four medicines | 1 month | 13.58% | **11.87%** | 13.58% | 13.58% |
| England, four medicines | 3 months | 17.92% | 15.42% | 15.42% | **15.31%** |
| 30 regional boards, combined group | 1 month | 12.48% | **10.59%** | 18.70% | 17.48% |
| 30 regional boards, combined group | 3 months | 17.47% | **16.20%** | 25.16% | 22.41% |

**Read the national three-month row carefully.** There are 48 scored series-months per method (4 × 12), totalling 18,844,369 actual items. The last-count rule accumulated 3,376,381 items of absolute error. The per-series rule accumulated about 2,884,655. Its 15.31% WAPE is **2.61 percentage points**, or about **14.6% relatively**, lower than 17.92%. Most of that gain was already achieved by all-LightGBM. The extra benefit of per-series selection was about **0.11 percentage points**.

**Which medicine gets more say?** Pooled WAPE gives high-volume series more influence. If each medicine gets equal weight by averaging the four individual WAPEs, national three-month error was 16.56% with all-LightGBM and 14.74% with per-series choices. The selected policy had −6.43% overall signed bias, indicating net underforecasting despite some large overforecasts.

The regional test contains 360 observations per horizon (30 × 12). Last available was the strongest simple method in the test for all four rows. Validation had actually selected damped Holt–Winters as the regional scope winner. Picking the best baseline after seeing the test is a descriptive comparison. [Base-method scorecard](../results/forecast_scorecard.csv) · [Policy scorecard](../results/forecast_policy_scorecard.csv) · [Per-series results](../results/forecast_policy_by_series.csv)

<a id="cases"></a>
## 8. Two real predictions, one revealing miss

These are individual rows from the archived test predictions, rounded to whole items for readability. Both are national three-month forecasts. Opening a row is a way to connect the abstract WAPE to something a planner can picture.

| What the planner knew or predicted | Semaglutide, Feb 2026 | Dapagliflozin, Aug 2026 |
|---|---:|---:|
| Origin and latest known month | Nov 2025 / Sep 2025 | May 2026 / Mar 2026 |
| Last available count used as forecast | 129,200 | 1,120,842 |
| LightGBM forecast | 118,044 | 1,237,298 |
| Actual items in the snapshot | 118,102 | 566,722 |
| Absolute LightGBM miss | 58 | 670,576 |
| Method the frozen policy used | Last available | LightGBM |

**Semaglutide.** The trees came within 58 items on this particular month. Nevertheless, the frozen policy chose last available because that method had performed best on earlier validation months. Its estimate of 129,200 overshot by 11,098. Swapping in the tree after seeing February’s total would make the evaluation unfair.

**Dapagliflozin.** In May the model learned from 107 eligible national examples and could see data through March. It forecast about 1.237 million items for August. The snapshot recorded about 0.567 million. Even repeating March would have overestimated by 554,120. The aggregate series shows a large change relative to the visible history. It cannot establish the cause. A planner could check the source, later releases and contextual records before committing to an explanation.

**Why this matters.** A low average error can coexist with a large miss on a high-volume medicine. A review meeting would benefit from seeing per-medicine results, signed bias and the largest misses alongside the portfolio average. To replay the records, filter the prediction CSV by `phase=test`, `scope=England`, `horizon=3` and the indicated `label` and `target`. [Recorded forecasts](../results/forecast_predictions.csv) · [Frozen choices](../results/forecast_policy_assignments.csv)

<a id="use"></a>
## 9. Use cases, failures and boundaries

| Who might use it | Decision it can support | What the person still needs |
|---|---|---|
| National demand planner | Compare volume scenarios and decide which medicine merits a deeper review. | A verified latest release, event context and uncertainty around the estimate. |
| Regional planning analyst | Identify boards whose observed volumes diverge from the expected combined trend. | Local context and consistent boundaries. The source supplies a regional combined total. |
| Procurement or patient-service lead | Begin a discussion about capacity or supply pressure. | Pack sizes, lead times, inventory, service volumes and an explicit mapping from items to the operational decision. |

**A method can fail spectacularly.** The custom damped Holt–Winters model recorded national three-month WAPE of approximately **9,646%**. The raw CSV stores this as a ratio of **96.4646**. Its aggregate absolute error was about 1.82 billion items. Such values are mathematically possible because forecasts can exceed actuals by a large multiple. Inspect the per-medicine predictions and fitted seasonal trends before relying on this implementation. [Complete candidate results](../results/forecast_scorecard.csv)

**Why regional selection underperformed.** The regional three-month per-series WAPE was 22.41%, versus 16.20% using LightGBM for every board. Six validation months offer little evidence for choosing among four methods independently for each board. This is a plausible explanation for the instability. Testing more validation windows would help establish whether it recurs.

**Data revisions matter.** This experiment uses one snapshot and a simulated release delay. On 27 November 2026 NHSBSA posted a September 2026 quality alert concerning the “Nationally Unidentified” category. The forecast results reproduce the bundled snapshot. The notice alone does not establish an effect on these medicine totals or explain the August miss. [NHSBSA dataset notices](https://opendata.nhsbsa.net/dataset/english-prescribing-dataset-epd-with-snomed-code)

**What a live pilot would add.** Archive each release as seen, repeat the backtest using those vintages, and produce prediction ranges checked against held-out months. Compare planner overrides with the original model, then measure service levels or stockouts with inventory and fulfilment data. The implemented project measures forecast error. It reports no realised savings or reductions in shortages.

<a id="run"></a>
## 10. Reproduce the results

Open the repository while signed into a GitHub account with access. Use **Code → Download ZIP**, extract the folder and open a terminal in the folder containing `requirements.txt`. Install Python 3.12 first. Git is needed for the full shared test suite. A CSV is a table you can open in a spreadsheet. You can inspect the saved forecasts and scorecards directly on GitHub, too. [Project and evaluated code revision](https://github.com/DebuG6290/zs-ads-portfolio/tree/caec684a7a533a4492323c9fd47f9508c7e3983c)

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m nhs_prescription_forecasting.backtest --national-extra data/nhs_dapagliflozin_2026-09.csv --out outputs/forecast
python -m nhs_prescription_forecasting.policy --predictions outputs/forecast/forecast_predictions.csv --out outputs/forecast
```

**Why two commands?** The first creates the walk-forward forecasts for every candidate. The second reads those predictions, chooses methods using the validation rows and evaluates the frozen rule on the test rows. Including `--national-extra` adds dapagliflozin and reproduces the four-medicine national result. To rerun just the rule on the checked-in forecasts, use the second command with `--predictions results/forecast_predictions.csv`.

| File in the output folder | What a new reader should inspect |
|---|---|
| `forecast_predictions.csv` | Row for one model, series, target and horizon. Compare `origin`, `latest_known`, `actual`, `predicted` and `training_examples`. |
| `forecast_metrics.json` and `forecast_scorecard.csv` | Data manifest, date ranges and base-model results. CSV percentage metrics are proportions, so 0.153 means 15.3%. |
| `forecast_by_series.csv` | Base-model errors for each medicine or board. |
| `forecast_policy_assignments.csv` | Which model each series received and whether the fallback was used. |
| `forecast_policy_scorecard.csv` and `forecast_policy_by_series.csv` | Pooled and per-series performance from each selection rule. |

**Quick verification.** Find `England,3,series_validation_winner` in the policy scorecard. Expect 48 examples, 18,844,369 actual items and WAPE about `0.15307781`. In the stable regional three-month row, expect 360 examples and about `0.22405019` for that same policy. If the national result covers three medicines, check the supplement argument. If reproducing on another release, check the calendar, scope and snapshot fingerprints before comparing numbers. [Base script](../nhs_prescription_forecasting/backtest.py) · [Policy script](../nhs_prescription_forecasting/policy.py) · [Saved example output](../results/forecast_policy_scorecard.csv)

<a id="tools"></a>
## 11. Tools and sources

| Tool or format | What it is | Its specific job |
|---|---|---|
| Python 3.12 | A programming language | Runs the reproducible data and evaluation pipeline. |
| pandas 2.2.3 | A library for labelled tables and dates | Reads CSVs, represents monthly periods, checks duplicates and groups results. |
| NumPy 2.3.5 | A library for numerical arrays | Computes log changes, rolling summaries and seasonal sine/cosine inputs. |
| LightGBM 4.6.0 | A gradient-boosted decision-tree library | Learns the change from the latest visible count for a particular horizon and scope. |
| SciPy 1.17.0 | A scientific-computing library | Its bounded optimiser fits the custom damped Holt–Winters parameters. |
| Git, GitHub, `unittest` | Version control, project hosting and Python’s test framework | Keep evidence inspectable and test the date cutoff, reconciliation, selection and timing guards. |

**Where to look in the code.** Follow `load_series`, `observed_history`, `features`, `build_examples` and `evaluate_horizon` to see what each forecast knew. Then follow `split_predictions`, `choose_models` and `evaluate` for the choice of model. [Forecast code](../nhs_prescription_forecasting/backtest.py) · [Policy code](../nhs_prescription_forecasting/policy.py) · [Data and cutoff tests](../tests/test_nhs_prescription_forecasting.py) · [Policy tests](../tests/test_nhs_prescription_forecasting.py) · [Pinned packages](../requirements.txt)

### Read the original sources

- **What NHS records count.** NHSBSA describes the English Prescribing Dataset and its item field. Read the linked product notes for the definitions and coverage of this project’s two derived snapshots. [NHSBSA](https://opendata.nhsbsa.net/dataset/english-prescribing-dataset-epd-with-snomed-code) · [Three-medicine snapshot](https://pharmainsight.co.uk/datasets/glp1-receptor-agonist-prescribing) · [National supplement source](https://pharmainsight.co.uk/datasets/most-prescribed-medicines-england)
- **Why evaluation moves forward in time.** Hyndman and Athanasopoulos illustrate rolling forecasting origins and multi-step evaluation in *Forecasting: Principles and Practice*. [Forecaster’s toolbox](https://otexts.com/fpp3/toolbox.html)
- **How the tree library works.** The official LightGBM guide explains leaf-wise tree growth and how the library handles numerical features. [LightGBM features](https://lightgbm.readthedocs.io/en/stable/Features.html)
- **Provenance.** The repository records the release, SHA-256 fingerprints and Open Government Licence v3.0 attribution for the NHS-derived data. [Source manifest](../data/ATTRIBUTION.md)

<a id="interview"></a>
## 12. Practise explaining the project

**“What was the problem in one sentence?”** A planning analyst needs a future monthly prescription-volume estimate even though the latest published count is already two months old. We tested methods on historical decisions under that timing constraint.

**“Why compare with repeating the last month?”** It is cheap, transparent and often competitive. A complex method earns its place by improving the decision metric on unseen months. At three months nationally, repeating the last available count produced 17.92% WAPE, versus 15.42% for all-LightGBM and 15.31% for the validation-selected per-medicine rule.

**“Why did you pick WAPE instead of precision?”** The model predicts a quantity. Predicting 900 items when 1,000 were dispensed is a miss of 100 items. Adding absolute misses and dividing by total actual volume expresses the error in operational units relative to demand. Precision is a metric for decisions such as flagging a sentence for review.

**“Did you prove that planners would save money?”** We measured out-of-sample forecast error. A financial result would require a model of how a forecast affects orders, availability and costs, plus operational data to test it. The decision I would take from this run is to evaluate pooled LightGBM for the boards and monitor errors and bias by medicine.

**“What would change your recommendation?”** Repeated prospective misses, a change in how a board is coded, or a data revision could all change the ranking of methods. I would inspect the individual forecasts and test a new vintage or time window before changing policy. The August dapagliflozin miss is a concrete example to show.

**Try this without looking.** You are preparing a three-month forecast for October with the same two-month lag. When do you issue it and which is the newest observed month? If the estimates for two medicines are 110 and 200 against actuals of 100 and 250, what are WAPE and bias?

**Answer.** Issue it in July, using data through May. Total absolute error is 10 + 50 = 60 over 350 actual items, giving **17.14% WAPE**. Signed error is 10 − 50 = −40, giving **−11.43% bias**. There was net underforecasting.

*Interview memory cue* “Target kya tha, us din kaunsa data available tha, simple method ko kitna beat kiya, aur sabse bada miss kya tha?” [Policy evidence](../results/forecast_policy_scorecard.csv)
