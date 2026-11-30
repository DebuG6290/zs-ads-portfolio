// Two order-up-to rules and tabular Q-learning with epsilon-greedy exploration.
import { actions, initialState, seededRandom, step } from "./inventory.mjs"

export function orderTo(state, target) {
  const amount = Math.max(0, target - state.onHand - state.nextArrival)
  return Math.min(actions.at(-1), 8 * Math.round(amount / 8))
}

export function fixedTarget(target) {
  return state => orderTo(state, target)
}

export function adaptiveTarget(weeksOfCover, buffer) {
  return state => orderTo(state, weeksOfCover * state.demandEstimate + buffer)
}

export function stateKey(state) {
  const stock = Math.min(18, Math.floor(state.onHand / 8))
  const inbound = state.nextArrival / 8
  const demand = Math.min(12, Math.floor(state.demandEstimate / 4))
  return [stock, inbound, demand].join(",")
}

export function trainQ(episodes, { alpha, gamma }, seed) {
  const table = new Map()
  const random = seededRandom(seed)
  for (const [episode, path] of episodes.entries()) {
    const progress = episode / Math.max(1, episodes.length - 1)
    const epsilon = 0.55 - 0.49 * progress
    let state = initialState()
    for (const [week, demand] of path.entries()) {
      const key = stateKey(state)
      let row = table.get(key)
      if (!row) {
        row = { values: actions.map(() => 0), visits: actions.map(() => 0) }
        table.set(key, row)
      }

      let choice
      if (random() < epsilon) {
        choice = Math.floor(random() * actions.length)
      } else {
        const best = Math.max(...row.values)
        const tied = row.values.flatMap((value, index) => value === best ? [index] : [])
        choice = tied[Math.floor(random() * tied.length)]
      }
      const transition = step(state, actions[choice], demand)
      const nextRow = table.get(stateKey(transition.nextState))
      const future = nextRow && week + 1 < path.length ? Math.max(...nextRow.values) : 0
      const target = -transition.cost + gamma * future
      row.values[choice] += alpha * (target - row.values[choice])
      row.visits[choice]++
      state = transition.nextState
    }
  }
  return table
}

export function qPolicy(table, fallback, minimumVisits) {
  return state => {
    const row = table.get(stateKey(state))
    if (!row) return fallback(state)
    let best = -1
    for (const [index, value] of row.values.entries()) {
      if (row.visits[index] >= minimumVisits && (best === -1 || value > row.values[best])) {
        best = index
      }
    }
    return best === -1 ? fallback(state) : actions[best]
  }
}
