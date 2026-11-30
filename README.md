# Pharma Inventory Replenishment with Reinforcement Learning

A stock planner must decide how much of a medicine to order this week. The shipment takes two weeks to arrive. Small orders can leave demand unfilled and large orders tie up stock. This project simulates that decision for one product and compares **tabular Q-learning** with two order-up-to rules on identical demand paths.

**Result.** The adaptive rule had the lowest mean cost on 180 held-out simulations. During demand surges, Q-learning filled **93.83%** of requested units versus **90.96%** for the adaptive rule, at **54.76** versus **43.71** cost units per week. All demand and costs are simulated.

[Beginner walkthrough](docs/walkthrough.md) · [Benchmark scorecard](results/scorecard.csv) · [Episode-level results](results/episodes.csv) · [Full metrics and experiment settings](results/metrics.json)

## Run the benchmark

Use Node.js 22 or later. The project uses JavaScript and the Node.js standard library.

~~~bash
git clone https://github.com/DebuG6290/pharma-inventory-rl.git
cd pharma-inventory-rl
node --test
node benchmark.mjs --out outputs
~~~

The final command regenerates the three files checked in under [results](results/). Compare the JSON configuration and scorecard to verify a rerun.

## How an order becomes a result

~~~mermaid
flowchart TD
    S["On-hand and incoming stock"] --> P["Choose a pack quantity"]
    E["Estimate from earlier demand"] --> P
    P -->|Two-week delay| L["Update shipments in transit"]
    S --> T["Serve from on-hand stock"]
    D["Demand arrives after the order"] --> T
    T --> C["Record held and unfilled units"]
    T --> L
    D --> N["Update demand estimate"]
    L --> F["Next week's observation"]
    N --> F
~~~

| Policy | Decision rule |
|---|---|
| Fixed order-up-to | Subtract the inventory position from a fixed target. Round the positive gap to an eligible pack size. |
| Adaptive order-up-to | Use recent demand to set the target. A validation grid picks the weeks of demand to cover and a buffer. |
| Tabular Q-learning | Learn a long-run reward for each bucketed stock, inbound and demand state and eligible action. When visit counts are low, use the adaptive rule. |

## Held-out performance

| Policy | Normal cost per week ↓ | Normal fill rate ↑ | Surge cost per week ↓ | Surge fill rate ↑ |
|---|---:|---:|---:|---:|
| Fixed target | 33.57 | 95.56% | 43.53 | 88.11% |
| Adaptive target | **27.21** | **96.48%** | 43.71 | 90.96% |
| Tabular Q-learning | 39.31 | 94.15% | 54.76 | **93.83%** |

![Weekly simulated policy costs on normal and surge episodes](docs/assets/weekly-policy-cost.svg)

The normal holdout combines steady, seasonal and step-up demand. The separate surge test adds occasional high-demand weeks. Each regime has 60 new 64-week episodes. All policies face the same demand per seed. Validation selects parameters before the holdout. Fill rate measures units served divided by units requested.

On the normal holdout, Q-learning cost **12.10** more per week than the adaptive rule. The 95% paired episode-bootstrap interval was **11.28 to 12.96**. On surges, Q-learning held **35.75** units on average at week-end. The adaptive rule held **17.42**. The extra inventory helped serve peaks and made this Q policy more expensive. [Regime cost, fill rate and inventory results](results/scorecard.csv)

## Code and evidence

| File | Purpose |
|---|---|
| [src/inventory.mjs](src/inventory.mjs) | Seeded demand paths, pack sizes, delayed arrivals and costs |
| [src/policies.mjs](src/policies.mjs) | Fixed target, demand-adaptive target and Q updates |
| [src/evaluate.mjs](src/evaluate.mjs) | Seed isolation, validation, matched holdout and paired uncertainty |
| [test/inventory.test.mjs](test/inventory.test.mjs) | Tests for delivery timing, decision information, reproducibility and scoring |
| [docs/walkthrough.md](docs/walkthrough.md) | Worked stock movement, Q update, use cases, limitations and references |

A deployment study would need transaction-level stock, historical orders and arrivals, supplier constraints, expiry data and a defined minimum service level. The simulator assumes a fixed supplier lead time and observes requested demand, including unmet units.
