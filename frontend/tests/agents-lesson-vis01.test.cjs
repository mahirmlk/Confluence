const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("agent workflow lab meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/agents/AgentWorkflowLab.tsx");

  // §4.1.5 math rendered with KaTeX (workflow budget inequality)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(BUDGET_TEX/u);
  assert.match(component, /role="math"/u);
  assert.match(component, /mathrm\{steps\}/u);

  // §4.1.3 evidence-outcome prediction graded vs measured result.evidence
  assert.match(component, /Predict before you run/u);
  assert.match(component, /Evidence outcome prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualOutcome/u);
  assert.match(component, /result\.evidence \? "found" : "fallback"/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Ask as data/u);
  assert.match(component, /Run the fixed workflow/u);
  assert.match(component, /Replay the trace/u);

  // §4.1.5 expandable derivation (halting budget + injection boundary)
  assert.match(component, /Derivation \(expandable\): why the budget guarantees stopping/u);
  assert.match(component, /proof of halting/u);

  // §4.1.5 span-kind highlighting chips with dimming
  assert.match(component, /Highlight kind:/u);
  assert.match(component, /aria-pressed=\{activeKind === kind\}/u);
  assert.match(component, /kindFor\(node\.operation\) !== activeKind \? \{ opacity: 0\.35 \}/u);
  assert.match(component, /span\.spanKind !== activeKind \? 0\.15 : 1/u);

  // §4.1.8/9 exports + next + version; honest simulation framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /agent-workflow-trace-recompute\.py/u);
  assert.match(component, /Export checksummed trace JSON/u);
  assert.match(component, /Next: MCP-shaped tools and guardrails/u);
  assert.match(component, /\/labs\/agents\/guardrails/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /Deterministic local simulation/u);
  assert.doesNotMatch(component, /fetch\(/u, "lab stays worker-local without network calls");
});
