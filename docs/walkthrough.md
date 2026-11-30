# From a weekly stock decision to Q-learning

## Who makes this decision

A pharma supply planner replenishes stock so a wholesaler, pharmacy network or distribution center can fulfil future requests. If the planner has 20 units available and requests arrive for 28 before the next shipment, 8 units are unfilled. Keeping extra stock helps with surprises, but storage capacity and capital are limited. A useful policy has to account for the delay between deciding and receiving.

The benchmark represents one inventory point and one generic product. The demand path is synthetic. There are no supplier or patient records.

## The stock ledger

An **order** is a decision to request units. An **arrival** adds units to the stock that can be used. **On hand** is the usable stock at the start of the week. **Inventory position** adds stock already due to arrive. The model loses requests it cannot serve that week. Those units never carry forward.

| Week | Starting stock | Order placed | Demand | Served | End stock | What arrives next week |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 8 | 24 | 10 | 8 | 0 | 16 ordered before week 0 |
| 1 | 16 | 0 | 16 | 16 | 0 | 24 ordered in week 0 |
| 2 | 24 | Decide from state | Generated afterward | Depends on demand | Depends on demand | 0 ordered in week 1 |

The week 0 order cannot fill the two unserved requests in that week. The week 0 cost is 24 units because there are 2 unfilled units at 9 each and an order setup charge of 6. Week 0 ends with zero units held.

The model charges **1** per unit on hand at week-end, **9** per unfilled unit and **6** each time a positive order is placed. These are hypothetical weights. They make service, stock and order frequency directly comparable inside the experiment. Unit purchase prices, expiry and cold-chain requirements are outside this model.

## What the rule can see

Before demand arrives, the policy receives on-hand units, the units due next week and a historical demand estimate. The starting estimate is 18 units. After each week the estimate blends 25% of actual requested demand with 75% of the old estimate. This is an **exponentially weighted moving average**. If the estimate was 12 and demand was 10, the new value is 11.5. The model observes both fulfilled and unfulfilled demand. In practice, inventory records can hide requests that could not be fulfilled.

All three policies can pick an order of 0, 8, 16, 24, 32, 40 or 48 units. For example, the selected adaptive rule uses 2.5 weeks of estimated demand plus a 24-unit buffer. With an estimate of 18, its target is 69. With 36 available and 16 inbound, its gap is 17. The nearest pack quantity is 16.

## Why reinforcement learning fits the question

A forecast estimates how much demand may arrive. Replenishment chooses an action that changes what will be available later. The two-week lag means the consequences can appear several steps after the decision. Q-learning uses repeated simulated decisions to estimate how much reward an action yields over time.

| Term | Meaning here |
|---|---|
| Observation | Stock today, stock due next week and recent demand estimate |
| State key | Stock in bins of 8, inbound shipment in packs, and demand in bins of 4 |
| Action | An allowed pack quantity |
| Reward | Weekly cost multiplied by minus one |
| Episode | A 72-week simulated history with 8 warmup weeks and 64 scored weeks for evaluation |
| Policy | The mapping from a current observation to an order |

The learner has a table with seven action scores per observed state bucket. With probability epsilon it explores an allowed action. Otherwise it tries an action with the current highest score. Epsilon drops from 0.55 to 0.06 during training. At evaluation time the policy chooses the highest-value action with enough training visits. It uses the adaptive rule when no action has enough evidence.

$$
Q_{\mathrm{new}}(s,a) = Q(s,a) + \alpha\big[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\big]
$$

Suppose the current score is −20, the cost this week is 24, and the next state's best score is −16. With discount γ = 0.90 the learning target is −24 − 14.4 = −38.4. With learning rate α = 0.08 the old score moves 8% of the way toward that target, to −21.472. The terminal update has zero future value.

The observed state compresses information. It does not explicitly identify the underlying demand regime or its seasonal phase. States sharing a bucket can also have different stock counts and recent histories. These are plausible contributors to poor learned decisions and separate ablations would be needed to isolate them. [Q-learning update and fallback code](../src/policies.mjs)

## How the experiment keeps the comparisons fair

| Split | Demand paths | How used |
|---|---:|---|
| Training | 6,000 | Learn the Q tables on shuffled steady, seasonal and upward-shift paths. |
| Validation | 108 | Try 7 fixed targets, 15 adaptive targets and 8 Q variants. Freeze each lowest-cost policy. |
| Normal holdout | 180 | Compare frozen policies on 60 unseen paths in each familiar regime. |
| Surge stress test | 60 | Test the frozen policies on paths with occasional extra demand. |

The seed ranges are disjoint. Policies see the same demand sequence per evaluation seed and start from the same inventory. They make independent orders so their later inventories differ. Start-up conditions are diluted by leaving the first eight weeks out of the score. The comparison bootstrap resamples whole matched episodes within each regime. A whole episode is the unit because adjacent weeks share stock and shipment history. [Benchmark code](../src/evaluate.mjs) · [Saved seed settings](../results/metrics.json)

Cost per week divides the total cost by scored weeks. Fill rate divides all served units by all requested units. The stockout-week rate counts weeks with any unfilled units. Those rates answer different questions. One week with 30 missing units counts as one stockout week and can still have a large effect on fill rate.

## Reading the results like a planner

**Normal demand.** The adaptive rule led on pooled cost and fill rate. Its cost was 27.21 per week and its fill rate was 96.48%. Q-learning ordered on 73.34% of weeks versus 94.40% for the adaptive rule. That saved setup charges. Q-learning still cost more because it held more stock on average and missed more units.

**Surges.** Q-learning served 93.83% of demand compared with 90.96% for the adaptive rule. Its extra stock raised average weekly cost by 11.04. An operations team would quantify how much it values a 2.87 percentage-point increase in fill rate before choosing a policy. The fixed rule was a little cheaper than the adaptive rule on surge costs and had a lower fill rate. [Full scenario scorecard](../results/scorecard.csv)

| If the planner asks… | Look at… |
|---|---|
| Which policy costs least this month? | The cost components and cost per week in the relevant demand regime |
| How often could the shelf run short? | Stockout-week rate and the distribution of unfulfilled units by episode |
| Can we handle a sudden demand increase? | Surge holdout fill and the stock or expense required to get it |
| Can a simple rule beat a complex model? | Validation-tuned adaptive rule versus the frozen Q policy on matched seeds |

A pilot would first replay actual order and arrival histories, check how missed demand is recorded, account for shelf life and service-level commitments, and test variable lead times. The reported numbers measure simulator behavior. The simulator does not estimate production savings or patient outcomes.

## Tools and references

- **JavaScript and Node.js.** JavaScript implements the stock ledger and algorithms. Node.js provides the command-line runner, file output, and test runner. There are no third-party packages. [Node.js test runner documentation](https://nodejs.org/api/test.html)
- **Seeded simulation and bootstrapping.** The generator creates reproducible demand and exploration. The paired bootstrap estimates variation in the cost difference using resampled demand episodes. [Experiment implementation](../src/evaluate.mjs)
- **Order-up-to rules.** Periodic review compares the current stock position to a level needed to cover expected demand. The benchmark checks stock every week. [MITx inventory policy notes](https://courses.edx.org/assets/courseware/v1/1aed951435b4231202cb4ff2c9b2d5b2/asset-v1%3AMITx%2BCTL.SC1x_1%2B3T2023%2Btype%40asset%2Bblock/W08_L1_ContinuousReviewPolicies_CLEAN.pdf)
- **Q-learning.** Watkins and Dayan describe the tabular update behind the learner. The paper's convergence conditions are stronger than the state and demand assumptions made in this simulation. [Original Q-learning paper](https://doi.org/10.1007/BF00992698)
