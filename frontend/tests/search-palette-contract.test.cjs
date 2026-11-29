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
  };

  assert.deepEqual(
    PALETTE_PAGES.map(({ label, href }) => [label, href]),
    [
      ["Home", "/"],
      ["Launch ML visualizer", "/app"],
      ["Algorithm encyclopedia", "/algorithms"],
      ["Reinforcement learning lab", "/labs/reinforcement"],
      ["Learning resources", "/resources"],
    ],
  );
  for (const { href } of PALETTE_PAGES) {
    const routeFile = routeFiles[href];
    assert.ok(routeFile, `no route fixture registered for ${href}`);
    assert.ok(fs.existsSync(path.resolve(__dirname, routeFile)), `route does not exist: ${href}`);
  }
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
