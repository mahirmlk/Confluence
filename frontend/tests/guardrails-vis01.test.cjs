const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("guardrails subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/agents/McpGuardrailsLab.tsx");

  // §4.1.5 math rendered with KaTeX (fail-closed allow predicate)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(POLICY_TEX/u);
  assert.match(component, /role="math"/u);
  assert.match(component, /mathrm\{allow\}\(call\)/u);

  // §4.1.3 write-outcome prediction graded vs pending/saved state
  assert.match(component, /Predict before you write/u);
  assert.match(component, /Write outcome prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualWriteOutcome/u);
  assert.match(component, /savedDrafts\.includes\(draft\)/u);
  assert.match(component, /setPredictionChecked\(false\); \}, \[draft\]/u);

  // §4.1.4 step-by-step strip mirroring numbered sections
  assert.match(component, /Discover capabilities/u);
  assert.match(component, /Inspect policy first/u);
  assert.match(component, /Observe the lifecycle/u);

  // §4.1.5 expandable derivation (fail-closed conjunction + revalidation)
  assert.match(component, /Derivation \(expandable\): fail-closed conjunctions/u);
  assert.match(component, /revalidates that stored text/u);

  // §4.1.5 audit outcome highlighting with dimming
  assert.match(component, /aria-pressed=\{activeOutcome === outcome\}/u);
  assert.match(component, /activeOutcome !== event\.outcome \? \{ opacity: 0\.35 \}/u);

  // §4.1.8/9 exports + next + version; honest not-wire-compatible framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /guardrails-audit-recompute\.py/u);
  assert.match(component, /\/labs\/agents"/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /not a wire-compatible MCP transport/u);
  assert.doesNotMatch(component, /fetch\(/u, "guardrails lab stays worker-local without network calls");
});
