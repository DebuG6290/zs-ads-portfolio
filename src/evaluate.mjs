// Frozen holdout evaluation. A demand path is shared by every policy on a seed.
import { actions, costs, demandPath, initialState, regimes, seededRandom, smoothing, step } from "./inventory.mjs"
import { adaptiveTarget, fixedTarget, qPolicy, trainQ } from "./policies.mjs"

export const config = Object.freeze({
  warmup: 8,
  scoredWeeks: 64,
  trainingEpisodes: 6000,
  trainingSeed: 20000,
  validationEpisodesPerRegime: 36,
  validationSeed: 40000,
  testEpisodesPerRegime: 60,
  testSeed: 60000,
  stressEpisodes: 60,
  stressSeed: 80000,
  explorationSeed: 42,
  bootstrapSeed: 90501,
  bootstrapResamples: 2000,
})

export function cases(scenarios, firstSeed, episodesPerRegime, weeks) {
  return scenarios.flatMap((regime, index) =>
    Array.from({ length: episodesPerRegime }, (_, episode) => {
      const seed = firstSeed + index * episodesPerRegime + episode
      return { regime, seed, path: demandPath(regime, seed, weeks) }
    })
  )
}

export function runEpisode(policy, scenario, warmup) {
  let state = initialState()
  const result = {
    regime: scenario.regime, seed: scenario.seed, weeks: 0, demand: 0,
    served: 0, lost: 0, stockout_weeks: 0, total_end_stock: 0, orders: 0, cost: 0,
  }
  for (const [week, demand] of scenario.path.entries()) {
    const order = policy(state)
    const transition = step(state, order, demand)
    state = transition.nextState
    if (week >= warmup) {
      result.weeks++
      result.demand += demand
      result.served += transition.served
      result.lost += transition.lost
      result.stockout_weeks += Number(transition.lost > 0)
      result.total_end_stock += transition.stock
      result.orders += Number(order > 0)
      result.cost += transition.cost
    }
  }
  return result
}

export function summarize(rows) {
  const total = key => rows.reduce((sum, row) => sum + row[key], 0)
  const weeks = total("weeks")
  const demand = total("demand")
  return {
    episodes: rows.length,
    scored_weeks: weeks,
    cost_per_week: total("cost") / weeks,
    fill_rate: demand > 0 ? total("served") / demand : null,
    stockout_week_rate: total("stockout_weeks") / weeks,
    end_stock_per_week: total("total_end_stock") / weeks,
    orders_per_week: total("orders") / weeks,
  }
}

function select(candidates, validation, warmup) {
  let winner
  const scores = []
  for (const candidate of candidates) {
    const score = summarize(validation.map(scenario => runEpisode(candidate.policy, scenario, warmup)))
    scores.push({ label: candidate.label, parameters: candidate.parameters, ...score })
    if (!winner || score.cost_per_week < winner.score.cost_per_week) winner = { ...candidate, score }
  }
  return { winner, scores }
}

export function pairedInterval(rows, reference, challenger, seed, nResamples) {
  const groups = new Map()
  const referenceBySeed = new Map(rows.filter(row => row.policy === reference).map(row => [row.seed, row]))
  const challengers = rows.filter(row => row.policy === challenger)
  for (const row of challengers) {
    const baseline = referenceBySeed.get(row.seed)
    if (!baseline || baseline.weeks !== row.weeks || baseline.regime !== row.regime || baseline.demand !== row.demand) {
      throw new Error("Paired scenarios must share a seed, regime, demand and number of weeks")
    }
    const values = groups.get(row.regime) ?? []
    values.push((row.cost - baseline.cost) / row.weeks)
    groups.set(row.regime, values)
  }
  if (challengers.length === 0 || challengers.length !== referenceBySeed.size) {
    throw new Error("Paired comparison requires equal nonempty samples")
  }
  const random = seededRandom(seed)
  const samples = []
  for (let i = 0; i < nResamples; i++) {
    let total = 0
    for (const values of groups.values()) {
      for (let j = 0; j < values.length; j++) total += values[Math.floor(random() * values.length)]
    }
    samples.push(total / challengers.length)
  }
  samples.sort((a, b) => a - b)
  const quantile = probability => samples[Math.floor(probability * (samples.length - 1))]
  return {
    reference, challenger,
    mean_delta_cost_per_week: [...groups.values()].flat().reduce((a, b) => a + b, 0) / challengers.length,
    percentile_95_interval: [quantile(0.025), quantile(0.975)],
    resamples: nResamples,
  }
}

function evaluateSplit(scenarios, policies, warmup, split) {
  return policies.flatMap(({ label, policy }) =>
    scenarios.map(scenario => ({ split, policy: label, ...runEpisode(policy, scenario, warmup) }))
  )
}

export function benchmark(settings = config) {
  const weeks = settings.warmup + settings.scoredWeeks
  const train = cases(regimes, settings.trainingSeed, settings.trainingEpisodes / regimes.length, weeks)
  const validation = cases(regimes, settings.validationSeed, settings.validationEpisodesPerRegime, weeks)
  const test = cases(regimes, settings.testSeed, settings.testEpisodesPerRegime, weeks)
  const stress = cases(["surge_stress"], settings.stressSeed, settings.stressEpisodes, weeks)
  const seeds = [...train, ...validation, ...test, ...stress].map(scenario => scenario.seed)
  if (seeds.length !== new Set(seeds).size) throw new Error("Experiment seed ranges overlap")

  const fixed = select(
    [52, 60, 68, 76, 84, 92, 100].map(target => ({
      label: "fixed_target", parameters: { target }, policy: fixedTarget(target),
    })),
    validation, settings.warmup,
  )
  const adaptive = select(
    [2.5, 3, 3.5].flatMap(cover => [0, 6, 12, 18, 24].map(buffer => ({
      label: "adaptive_target", parameters: { cover, buffer }, policy: adaptiveTarget(cover, buffer),
    }))),
    validation, settings.warmup,
  )

  const paths = train.map(scenario => scenario.path)
  const shuffle = seededRandom(settings.explorationSeed + 1)
  for (let index = paths.length - 1; index > 0; index--) {
    const other = Math.floor(shuffle() * (index + 1))
    const path = paths[index]
    paths[index] = paths[other]
    paths[other] = path
  }
  const qCandidates = [0.03, 0.08].flatMap(alpha => [0.90, 0.97].flatMap(gamma => {
    const table = trainQ(paths, { alpha, gamma }, settings.explorationSeed)
    return [12, 35].map(minimumVisits => ({
      label: "tabular_q", parameters: { alpha, gamma, minimumVisits, learnedStates: table.size },
      policy: qPolicy(table, adaptive.winner.policy, minimumVisits),
    }))
  }))
  const learned = select(qCandidates, validation, settings.warmup)
  const policies = [fixed.winner, adaptive.winner, learned.winner]
  const strongestRule = [fixed.winner, adaptive.winner].sort(
    (left, right) => left.score.cost_per_week - right.score.cost_per_week
  )[0].label

  const testRows = evaluateSplit(test, policies, settings.warmup, "test")
  const stressRows = evaluateSplit(stress, policies, settings.warmup, "stress")
  const episodes = [...testRows, ...stressRows]
  const scorecards = []
  for (const { label } of policies) {
    const policyRows = testRows.filter(row => row.policy === label)
    scorecards.push({ split: "test", regime: "pooled", policy: label, ...summarize(policyRows) })
    for (const regime of regimes) {
      scorecards.push({
        split: "test", regime, policy: label, ...summarize(policyRows.filter(row => row.regime === regime)),
      })
    }
    scorecards.push({
      split: "stress", regime: "surge_stress", policy: label,
      ...summarize(stressRows.filter(row => row.policy === label)),
    })
  }
  const metrics = {
    settings,
    simulator: { lead_weeks: 2, actions, costs, smoothing, initial_state: initialState() },
    selected: policies.map(({ label, parameters, score }) => ({ label, parameters, validation: score })),
    validation_grid: [...fixed.scores, ...adaptive.scores, ...learned.scores],
    scorecards,
    paired_test: pairedInterval(
      testRows, strongestRule, learned.winner.label, settings.bootstrapSeed, settings.bootstrapResamples,
    ),
    paired_stress: pairedInterval(
      stressRows, strongestRule, learned.winner.label, settings.bootstrapSeed + 1, settings.bootstrapResamples,
    ),
  }
  return { metrics, episodes }
}

export function toCsv(rows) {
  const fields = Object.keys(rows[0])
  return [fields.join(","), ...rows.map(row => fields.map(key => row[key]).join(","))].join("\n") + "\n"
}
