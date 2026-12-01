"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const {
  MAX_RESULTS,
  PALETTE_PAGES,
  filterPaletteItems,
} = require("../src/components/layout/search-palette-contract.cjs");

test("palette pages point only to routes that exist in the current app", () => {
  const routeFiles = {
    "/": "../src/app/page.tsx",
    "/app": "../src/app/app/page.tsx",
    "/algorithms": "../src/app/algorithms/page.tsx",
    "/labs/reinforcement": "../src/app/labs/reinforcement/page.tsx",
    "/resources": "../src/app/resources/page.tsx",
    "/datasets": "../src/app/datasets/page.tsx",
    "/labs/neural": "../src/app/labs/neural/page.tsx",
    "/labs/ml/logistic-regression": "../src/app/labs/ml/logistic-regression/page.tsx",
    "/labs/pipelines": "../src/app/labs/pipelines/page.tsx",
    "/labs/agents": "../src/app/labs/agents/page.tsx",
    "/labs/agents/guardrails": "../src/app/labs/agents/guardrails/page.tsx",
    "/labs/agent-evaluation": "../src/app/labs/agent-evaluation/page.tsx",
    "/labs/vision": "../src/app/labs/vision/page.tsx",
    "/labs/generative": "../src/app/labs/generative/page.tsx",
    "/labs/retrieval": "../src/app/labs/retrieval/page.tsx",
    "/learn": "../src/app/learn/page.tsx",
    "/labs/foundations/vectors": "../src/app/labs/foundations/vectors/page.tsx",
    "/labs/transformer": "../src/app/labs/transformer/page.tsx",
    "/labs/tokenizer": "../src/app/labs/tokenizer/page.tsx",
    "/labs/text-generation": "../src/app/labs/text-generation/page.tsx",
    "/labs/inference-efficiency": "../src/app/labs/inference-efficiency/page.tsx",
    "/labs/forecasting": "../src/app/labs/forecasting/page.tsx",
  };

  assert.deepEqual(
    PALETTE_PAGES.map(({ label, href }) => [label, href]),
    [
      ["Home", "/"],
      ["Launch ML visualizer", "/app"],
      ["Algorithm encyclopedia", "/algorithms"],
      ["Reinforcement learning lab", "/labs/reinforcement"],
      ["Learning resources", "/resources"],
      ["Dataset Studio", "/datasets"],
      ["Neural network lab", "/labs/neural"],
      ["Logistic regression lab", "/labs/ml/logistic-regression"],
      ["Pipeline engineering and leakage lab", "/labs/pipelines"],
      ["Agent workflow lab", "/labs/agents"],
      ["Agent guardrails lesson", "/labs/agents/guardrails"],
      ["Agent evaluation lab", "/labs/agent-evaluation"],
      ["Computer vision lab", "/labs/vision"],
      ["Analytic diffusion lab", "/labs/generative"],
      ["Retrieval lab", "/labs/retrieval"],
      ["Learn foundations", "/learn"],
      ["Vectors and similarity", "/labs/foundations/vectors"],
      ["Transformer microscope", "/labs/transformer"],
      ["Tokenizer and position lab", "/labs/tokenizer"],
      ["Next-token sampling lab", "/labs/text-generation"],
      ["Inference efficiency lab", "/labs/inference-efficiency"],
      ["Forecasting and anomaly lab", "/labs/forecasting"],
    ],
  );
  for (const { href } of PALETTE_PAGES) {
    const routeFile = routeFiles[href];
    assert.ok(routeFile, `no route fixture registered for ${href}`);
    assert.ok(fs.existsSync(path.resolve(__dirname, routeFile)), `route does not exist: ${href}`);
  }
});

test("vision lab is discoverable by its scientific domain in the palette", () => {
  assert.deepEqual(filterPaletteItems(PALETTE_PAGES, "vision"), [
    { label: "Computer vision lab", href: "/labs/vision", hint: "Lab" },
  ]);
});

test("analytic diffusion lab is discoverable in the palette", () => {
  assert.deepEqual(filterPaletteItems(PALETTE_PAGES, "diffusion"), [
    { label: "Analytic diffusion lab", href: "/labs/generative", hint: "Lab" },
  ]);
});

test("search filters real algorithm metadata and caps results", () => {
  const algorithms = [
    { label: "K Nearest Neighbors", name: "knn", taxonomyTag: "neighbors", family: "classification" },
    { label: "K Means", name: "kmeans", taxonomyTag: "centroids", family: "clustering" },
  ];

  assert.deepEqual(filterPaletteItems(algorithms, "cluster"), [algorithms[1]]);
  assert.deepEqual(filterPaletteItems(algorithms, "   "), algorithms);
  assert.deepEqual(filterPaletteItems(algorithms, "", 1), algorithms.slice(0, 1));
  assert.equal(MAX_RESULTS, 7);
});
