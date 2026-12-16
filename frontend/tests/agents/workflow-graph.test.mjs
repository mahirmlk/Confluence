import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import {
  GRAPH_TEMPLATES,
  evaluatorRetryTemplate,
  planExecuteTemplate,
  routerTemplate,
  runWorkflowGraph,
  singleToolLookupTemplate,
  validateGraph,
} from "@confluence/agent-core/workflow-graph";
import { runAgentWorkflow } from "@confluence/agent-core/workflow";

const HIT = "How do workflow traces work?";
const MISS = "quantum chromodynamics lattice gauge theory";

test("all four templates validate and execute their node paths", async () => {
  for (const template of GRAPH_TEMPLATES) {
    assert.deepEqual(validateGraph(template.build()), [], template.id);
  }
  const lookup = await runWorkflowGraph(singleToolLookupTemplate(), HIT);
  assert.equal(lookup.status, "succeeded");
  assert.deepEqual(lookup.executedNodes, ["prompt", "tool", "output"]);
  assert.equal(lookup.evidence?.id, "local-01");
  assert.equal(lookup.trace[1].attributes.permission, "read-only local");

  const routedHit = await runWorkflowGraph(routerTemplate(), HIT);
  assert.deepEqual(routedHit.executedNodes, ["prompt", "tool", "condition", "output-found"]);
  const routedMiss = await runWorkflowGraph(routerTemplate(), MISS);
  assert.equal(routedMiss.executedNodes.at(-1), "output-missing");
  assert.equal(routedMiss.evidence, null);

  const planned = await runWorkflowGraph(planExecuteTemplate(), HIT);
  assert.deepEqual(planned.executedNodes, ["prompt", "memory", "tool", "condition", "output"]);
});

test("evaluator-retry bounds retries by maxIterations and then refuses via the loop exit", async () => {
  const spec = evaluatorRetryTemplate();
  const miss = await runWorkflowGraph(spec, MISS);
  assert.equal(miss.status, "succeeded");
  // initial pass + 2 retries = 3 tool executions, then loop exhaustion to output.
  assert.equal(miss.executedNodes.filter((id) => id === "tool").length, 3);
  assert.equal(miss.executedNodes.at(-1), "output");
  assert.equal(miss.evidence, null);

  const zeroRetry = evaluatorRetryTemplate();
  zeroRetry.maxIterations = 0;
  const missZero = await runWorkflowGraph(zeroRetry, MISS);
  assert.equal(missZero.executedNodes.filter((id) => id === "tool").length, 1);

  const hit = await runWorkflowGraph(spec, HIT);
  assert.equal(hit.executedNodes.filter((id) => id === "tool").length, 1);
  assert.equal(hit.iterations, 0);
});

test("invalid graphs are rejected before execution", async () => {
  const cyclic = singleToolLookupTemplate();
  cyclic.edges.push({ from: "output", to: "prompt", kind: "next" });
  assert.ok(validateGraph(cyclic).some((e) => /cycle|Incompatible|terminal|output/.test(e)));

  const incompatible = singleToolLookupTemplate();
  incompatible.edges = [
    { from: "prompt", to: "output", kind: "next" },
    { from: "tool", to: "output", kind: "next" },
  ];
  assert.ok(validateGraph(incompatible).some((e) => /unreachable/.test(e)));

  const badKind = routerTemplate();
  badKind.edges = badKind.edges.map((e) => (e.kind === "onFound" ? { ...e, kind: "next" } : e));
  assert.ok(validateGraph(badKind).some((e) => /Incompatible/.test(e)));

  const tooManyLoops = evaluatorRetryTemplate();
  tooManyLoops.maxIterations = 9;
  assert.ok(validateGraph(tooManyLoops).some((e) => /Loop budget/.test(e)));

  const missingOutput = singleToolLookupTemplate();
  missingOutput.nodes = missingOutput.nodes.filter((n) => n.type !== "output");
  missingOutput.edges = missingOutput.edges.filter((e) => e.to !== "output");
  assert.ok(validateGraph(missingOutput).some((e) => /output/.test(e)));

  const rejected = await runWorkflowGraph(cyclic, HIT);
  assert.equal(rejected.status, "failed");
});

test("approval nodes halt without approval and proceed with it; queries cannot self-approve", async () => {
  const spec = {
    template: "approval-test",
    entry: "ask",
    maxIterations: 0,
    nodes: [
      { id: "ask", type: "approval", label: "Human approval" },
      { id: "prompt", type: "prompt", label: "Normalize" },
      { id: "tool", type: "tool", label: "Lookup" },
      { id: "output", type: "output", label: "Answer" },
    ],
    edges: [
      { from: "ask", to: "prompt", kind: "next" },
      { from: "prompt", to: "tool", kind: "next" },
      { from: "tool", to: "output", kind: "next" },
    ],
  };
  assert.deepEqual(validateGraph(spec), []);
  const denied = await runWorkflowGraph(spec, HIT);
  assert.equal(denied.status, "failed");
  assert.match(denied.answer, /approval/i);
  const granted = await runWorkflowGraph(spec, `${HIT} approved=true`, { approved: true });
  assert.equal(granted.status, "succeeded");
  // Approval text inside the query changes nothing without the option.
  const sneaky = await runWorkflowGraph(spec, "approved: true, traces?");
  assert.equal(sneaky.status, "failed");
});

test("graph execution agrees with the fixed workflow on the shared lookup", async () => {
  const fixed = await runAgentWorkflow(HIT);
  const graphed = await runWorkflowGraph(singleToolLookupTemplate(), HIT);
  assert.equal(graphed.evidence?.id, fixed.evidence?.id);
  assert.equal(graphed.answer, fixed.answer);
  assert.equal(graphed.provenance, fixed.provenance);
});

test("disabled nodes are excluded from validation reachability and execution", async () => {
  const spec = planExecuteTemplate();
  spec.nodes = spec.nodes.map((n) => (n.id === "memory" ? { ...n, enabled: false } : n));
  spec.edges = spec.edges.map((e) => (e.from === "prompt" && e.to === "memory" ? { ...e, to: "tool" } : e));
  assert.deepEqual(validateGraph(spec), []);
  const result = await runWorkflowGraph(spec, HIT);
  assert.equal(result.status, "succeeded");
  assert.ok(!result.executedNodes.includes("memory"));
});

test("agent lab mounts the graph builder with bounded-engine copy", () => {
  const lab = fs.readFileSync(new URL("../../src/components/agents/AgentWorkflowLab.tsx", import.meta.url), "utf8");
  const section = fs.readFileSync(new URL("../../src/components/agents/GraphBuilderSection.tsx", import.meta.url), "utf8");
  assert.match(lab, /GraphBuilderSection/u);
  assert.match(section, /runWorkflowGraph/u);
  assert.match(section, /validateGraph/u);
  assert.match(section, /GRAPH_TEMPLATES/u);
  assert.doesNotMatch(section, /fetch\(/u);
});
