const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("agent evaluation subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/agents/AgentEvaluationLab.tsx");

  // §4.1.5 math rendered with KaTeX (coverage, check-rate definitions)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(COVERAGE_TEX/u);
  assert.match(component, /katex\.renderToString\(RATE_TEX/u);
  assert.match(component, /role="math"/u);
  assert.match(component, /mathrm\{coverage\}/u);

  // §4.1.3 coverage-band prediction graded vs measured summary.coverage
  assert.match(component, /Predict before you run the suite/u);
  assert.match(component, /Coverage prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualCoverageBand/u);
  assert.match(component, /result\.summary\.coverage >= 1/u);
  assert.match(component, /setPredictionChecked\(false\)/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Run the fixed suite/u);
  assert.match(component, /Read per-case checks/u);
  assert.match(component, /Compare rates honestly/u);

  // §4.1.5 expandable derivation (denominators, unavailable-vs-zero, 4-case limits)
  assert.match(component, /Derivation \(expandable\): denominators, unavailable-vs-zero/u);
  assert.match(component, /25-point steps/u);

  // §4.1.5 case-status highlighting with dimming
  assert.match(component, /aria-pressed=\{activeStatus === status\}/u);
  assert.match(component, /item\.status !== activeStatus \? \{ opacity: 0\.35 \}/u);

  // §4.1.8/9 exports + next + version; honest fixed-suite framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /agent-evaluation-recompute\.py/u);
  assert.match(component, /Export case report CSV/u);
  assert.match(component, /Export checksummed evaluation JSON/u);
  assert.match(component, /\/labs\/agents\/guardrails/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /not general agent quality or production reliability/u);
  assert.doesNotMatch(component, /fetch\(/u, "evaluation lab stays worker-local without network calls");
});
