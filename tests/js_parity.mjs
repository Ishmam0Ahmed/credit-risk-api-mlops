// Usage: node tests/js_parity.mjs <model.json> <golden.json>  -> prints JS outputs as JSON
import { readFileSync } from "node:fs";
import { score } from "../web/scorer.js";

const model = JSON.parse(readFileSync(process.argv[2], "utf8"));
const golden = JSON.parse(readFileSync(process.argv[3], "utf8"));
const out = golden.cases.map((c) => {
  const r = score(model, c.request, true);
  return { raw: r._raw, phi: Array.from(r._phi), decision: r.decision, score: r.score, band: r.risk_band,
    reasons: r.reasons.map((x) => x.feature) };
});
process.stdout.write(JSON.stringify(out));
