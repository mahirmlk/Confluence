import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { LEARNING_PATHS } from "../../node_modules/@confluence/learn-core/src/learning-paths.mjs";
import { deriveConceptGraph, layoutConceptGraph } from "../../node_modules/@confluence/learn-core/src/concept-graph.mjs";

test("concept graph merges shared destinations and keeps every edge internal", () => {
  const graph = deriveConceptGraph(LEARNING_PATHS);
  const nodeIds = new Set(graph.nodes.map((node) => node.id));
  assert.equal(nodeIds.size, graph.nodes.length, "node ids are unique");

  const totalSteps = LEARNING_PATHS.reduce((sum, path) => sum + path.steps.length, 0);
  assert.ok(graph.nodes.length < totalSteps, "shared destinations actually merge");
  assert.ok(graph.nodes.length >= 12);

  const expectedEdges = LEARNING_PATHS.reduce((sum, path) => sum + Math.max(0, path.steps.length - 1), 0);
  assert.equal(graph.edges.length, expectedEdges);
  for (const edge of graph.edges) {
    assert.ok(nodeIds.has(edge.from), `dangling from: ${edge.from}`);
    assert.ok(nodeIds.has(edge.to), `dangling to: ${edge.to}`);
    assert.notEqual(edge.from, edge.to);
  }

  const workspace = graph.nodes.find((node) => node.href === "/workspace");
  assert.ok(workspace, "workspace node exists");
  assert.ok(workspace.pathIds.length > 1, "workspace is shared across paths");
  assert.ok(graph.shared.some((node) => node.href === "/workspace"));
  for (const node of graph.shared) assert.ok(node.pathIds.length > 1);
});

test("layout assigns finite layered positions covering every node", () => {
  const graph = deriveConceptGraph(LEARNING_PATHS);
  const layout = layoutConceptGraph(graph);
  assert.equal(Object.keys(layout.positions).length, graph.nodes.length);
  for (const node of graph.nodes) {
    const position = layout.positions[node.id];
    assert.ok(Number.isFinite(position.x) && Number.isFinite(position.y));
    assert.equal(position.layer, node.depth);
  }
  assert.ok(layout.width > 0 && layout.height > 0 && layout.layers >= 4);
});

test("learn page renders the derived concept graph section", () => {
  const component = fs.readFileSync(path.join(import.meta.dirname, "../../src/app/learn/ConceptGraphSection.tsx"), "utf8");
  const page = fs.readFileSync(path.join(import.meta.dirname, "../../src/app/learn/page.tsx"), "utf8");
  assert.match(component, /deriveConceptGraph\(LEARNING_PATHS\)/u);
  assert.match(component, /layoutConceptGraph/u);
  assert.match(component, /Concept graph/u);
  assert.match(page, /ConceptGraphSection/u);
  assert.doesNotMatch(component, /fetch\(/u);
});
