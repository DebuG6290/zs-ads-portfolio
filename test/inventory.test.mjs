import { strict as assert } from "node:assert"
import { test } from "node:test"
import { demandPath, step } from "../src/inventory.mjs"
import { adaptiveTarget, qPolicy, stateKey, trainQ } from "../src/policies.mjs"
import { benchmark, cases, config, pairedInterval, runEpisode, summarize } from "../src/evaluate.mjs"

test("this week's order arrives only after two weeks", () => {
  const before = { onHand: 8, nextArrival: 16, demandEstimate: 12 }
  const week0 = step(before, 24, 10)
  assert.equal(week0.served, 8)
  assert.equal(week0.lost, 2)
  assert.equal(week0.cost, 24)
  assert.deepEqual(week0.nextState, { onHand: 16, nextArrival: 24, demandEstimate: 11.5 })
  const week1 = step(week0.nextState, 0, 16)
  assert.equal(week1.nextState.onHand, 24)
  assert.equal(week1.nextState.nextArrival, 0)
})

test("the simulator rejects invalid orders and is deterministic for a seed", () => {
  const before = { onHand: 8, nextArrival: 16, demandEstimate: 12 }
  assert.throws(() => step(before, 7, 10), /allowed pack/)
  assert.throws(() => step(before, 8, -1), /nonnegative/)
  assert.throws(() => demandPath("unknown", 50, 2), /Unknown/)
  assert.deepEqual(demandPath("seasonal", 81, 72), demandPath("seasonal", 81, 72))
  assert.notDeepEqual(demandPath("seasonal", 81, 72), demandPath("seasonal", 82, 72))
})

test("policy decisions only see current state and the previous demand estimate", () => {
  const decisions = path => {
    const observations = []
    runEpisode(state => {
      observations.push(state)
      return 0
    }, { seed: 1, regime: "demo", path }, 0)
    return observations
  }
  assert.deepEqual(decisions([10, 10, 99]).slice(0, 3), decisions([10, 10, 0]).slice(0, 3))
})

test("Q policy uses supported actions and falls back for unseen state", () => {
  const state = { onHand: 20, nextArrival: 8, demandEstimate: 18 }
  const fallback = adaptiveTarget(2.5, 24)
  const table = new Map([[stateKey(state), { visits: [0, 10, 0, 35, 0, 0, 0], values: [0, -3, 0, -5, 0, 0, 0] }]])
  assert.equal(qPolicy(table, fallback, 35)(state), 24)
  assert.equal(qPolicy(table, fallback, 40)(state), fallback(state))
  assert.equal(qPolicy(new Map(), fallback, 35)(state), fallback(state))
})

test("terminal Q update uses only the immediate reward", () => {
  const table = trainQ([[20]], { alpha: 0.5, gamma: 0.9 }, 42)
  const [row] = table.values()
  assert.equal(row.visits.reduce((sum, visits) => sum + visits, 0), 1)
  const chosen = row.visits.indexOf(1)
  const expectedCost = chosen === 0 ? 16 : 22
  assert.equal(row.values[chosen], -0.5 * expectedCost)
})

test("scoring skips warmup and fill rate is weighted by units requested", () => {
  const row = runEpisode(() => 0, { seed: 1, regime: "demo", path: [20, 40, 10] }, 1)
  assert.equal(row.weeks, 2)
  assert.equal(row.demand, 50)
  assert.equal(row.served, 32)
  assert.equal(row.lost, 18)
  assert.equal(summarize([row]).fill_rate, 32 / 50)
})

test("paired comparisons require the same exogenous demand and episode horizon", () => {
  const paths = cases(["steady"], 10, 2, 10)
  const rows = ["baseline", "same"].flatMap(policy =>
    paths.map(path => ({ policy, ...runEpisode(() => 24, path, 1) }))
  )
  assert.deepEqual(pairedInterval(rows, "baseline", "same", 30, 20).percentile_95_interval, [0, 0])
  rows.at(-1).demand++
  assert.throws(() => pairedInterval(rows, "baseline", "same", 30, 20), /Paired scenarios/)
})

test("the full evaluation entry point isolates train, validation and holdout", () => {
  const settings = { ...config, trainingEpisodes: 6, validationEpisodesPerRegime: 2,
    testEpisodesPerRegime: 2, stressEpisodes: 2, bootstrapResamples: 10 }
  const { metrics, episodes } = benchmark(settings)
  assert.equal(metrics.selected.length, 3)
  assert.equal(episodes.length, 24)
  for (const row of episodes) assert.equal(row.served + row.lost, row.demand)
  assert.throws(() => benchmark({ ...settings, testSeed: settings.validationSeed }), /seed ranges overlap/)
})
