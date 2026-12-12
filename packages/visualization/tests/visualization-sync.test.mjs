import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = [
  "colors.ts",
  "line-chart-contract.mjs",
  "line-chart-contract.d.mts",
  "provenance-copy.mjs",
  "provenance-copy.d.mts",
];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/visualization", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/visualization");
  assert.equal(pkg.private, true);
  for (const sub of ["colors", "line-chart-contract", "provenance-copy"]) {
    assert.ok(pkg.exports[`./${sub}`], `missing export ./${sub}`);
  }
  assert.match(pkg.scripts.sync, /sync-visualization/u);
});

test("package sources run standalone (contract projection + colormap)", async () => {
  const chart = await import("../src/line-chart-contract.mjs");
  const contract = chart.createLineChartContract({
    xAxis: { label: "epoch", unit: "step" },
    yAxis: { label: "loss", unit: "nll" },
    provenance: "live-computation",
    series: [{ id: "s1", label: "train", points: [{ x: 0, y: 1 }, { x: 1, y: 0.5 }] }],
  });
  const projected = chart.projectLineChart(contract, { left: 10, top: 5, width: 100, height: 50 });
  assert.equal(projected[0].points.length, 2);
  assert.ok(Math.abs(projected[0].points[0].px - 10) < 1e-9);
  assert.ok(Math.abs(projected[0].points[1].px - 110) < 1e-9);
  assert.match(chart.summarizeLineChart(contract), /live-computation/u);
  assert.throws(() => chart.createLineChartContract({
    xAxis: { label: "epoch", unit: "step" },
    yAxis: { label: "loss", unit: "nll" },
    provenance: "live-computation",
    series: [{ id: "s1", label: "train", points: [{ x: 0, y: Number.NaN }] }],
  }), TypeError);
  const colors = await import("../src/colors.ts");
  const mid = colors.regressionColormap(0.5);
  assert.equal(mid.length, 3);
  assert.ok(mid.every((v) => Number.isInteger(v) && v >= 0 && v <= 255));
  assert.equal(colors.CLASS_COLORS.length, colors.CLASS_COLOR_HEX.length);
});
