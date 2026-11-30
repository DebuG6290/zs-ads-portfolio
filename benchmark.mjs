import { mkdir, writeFile } from "node:fs/promises"
import { join } from "node:path"
import { parseArgs } from "node:util"
import { benchmark, toCsv } from "./src/evaluate.mjs"

const { values: { out } } = parseArgs({ options: { out: { type: "string", default: "outputs" } } })
const { metrics, episodes } = benchmark()
await mkdir(out, { recursive: true })
await Promise.all([
  writeFile(join(out, "metrics.json"), JSON.stringify(metrics, null, 2) + "\n"),
  writeFile(join(out, "scorecard.csv"), toCsv(metrics.scorecards)),
  writeFile(join(out, "episodes.csv"), toCsv(episodes)),
])
console.table(metrics.scorecards.filter(row => row.regime === "pooled" || row.split === "stress"))
