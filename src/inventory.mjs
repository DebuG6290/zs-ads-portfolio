// A weekly inventory simulator and demand generators.
export const actions = Object.freeze([0, 8, 16, 24, 32, 40, 48])
export const costs = Object.freeze({ holding: 1, lostDemand: 9, order: 6 })
export const smoothing = 0.25
export const regimes = Object.freeze(["steady", "seasonal", "step_up"])

// A local seeded pseudo-random generator keeps demand, exploration and bootstrap separate.
export function seededRandom(seed) {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let value = Math.imul(state ^ (state >>> 15), state | 1)
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61)
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296
  }
}

export function initialState() {
  return { onHand: 36, nextArrival: 16, demandEstimate: 18 }
}

export function step(state, order, demand) {
  if (!actions.includes(order)) throw new RangeError("Order must use an allowed pack size")
  if (!Number.isInteger(demand) || demand < 0) throw new RangeError("Demand must be a nonnegative integer")

  const served = Math.min(state.onHand, demand)
  const lost = demand - served
  const stock = state.onHand - served
  const cost = costs.holding * stock + costs.lostDemand * lost + costs.order * Number(order > 0)
  const demandEstimate = smoothing * demand + (1 - smoothing) * state.demandEstimate

  // Last week's order arrives at t+1. The order placed here arrives at t+2.
  const nextState = { onHand: stock + state.nextArrival, nextArrival: order, demandEstimate }
  return { nextState, served, lost, stock, cost }
}

export function demandPath(regime, seed, weeks) {
  if (!regimes.includes(regime) && regime !== "surge_stress") {
    throw new RangeError("Unknown demand regime: " + regime)
  }
  const random = seededRandom(seed)
  const phase = random() * 2 * Math.PI
  const shiftWeek = 22 + Math.floor(random() * 13)
  const path = []
  for (let week = 0; week < weeks; week++) {
    const season = Math.sin((2 * Math.PI * week) / 18 + phase)
    const standardNormal = Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random())
    let demand = 18 + 4 * standardNormal
    if (regime === "seasonal") {
      demand += 8 * season
    } else if (regime === "step_up") {
      demand = (week < shiftWeek ? 14 : 29) + 4.5 * standardNormal
    } else if (regime === "surge_stress") {
      demand = 22 + 4 * season + 5 * standardNormal
      if (random() < 0.14) demand += 17 + Math.floor(random() * 16)
    }
    path.push(Math.max(0, Math.round(demand)))
  }
  return path
}
