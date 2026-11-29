import assert from "node:assert/strict";
import test from "node:test";

import {
  createLineChartContract,
  projectLineChart,
  summarizeLineChart,
} from "../../src/lib/visualization/line-chart-contract.mjs";

const input = {
  xAxis: { label: "Training size", unit: "examples" },
  yAxis: { label: "Metric score", unit: "unitless" },
  provenance: "live-computation",
  series: [
    {
      id: "train",
      label: "Training",
      points: [{ x: 10, y: 0.2 }, { x: 50, y: 0.6 }, { x: 1000, y: 0.8 }],
    },
  ],
};

test("projects observations using their measured x coordinates, not array index", () => {
  const contract = createLineChartContract(input);
  const [series] = projectLineChart(contract, { left: 20, top: 10, width: 100, height: 80 });

  assert.equal(series.points[0].px, 20);
  assert.ok(Math.abs(series.points[1].px - 24.04040404040404) < 1e-12);
  assert.equal(series.points[2].px, 120);
  assert.equal(series.points[2].x, 1000);
});

test("rejects non-finite values, unordered x-values, duplicate IDs, and missing units", () => {
  assert.throws(
    () => createLineChartContract({ ...input, series: [{ ...input.series[0], points: [{ x: 0, y: NaN }] }] }),
    /finite number/,
  );
  assert.throws(
    () => createLineChartContract({ ...input, series: [{ ...input.series[0], points: [{ x: 2, y: 1 }, { x: 1, y: 2 }] }] }),
    /strictly increasing/,
  );
  assert.throws(
    () => createLineChartContract({ ...input, series: [input.series[0], input.series[0]] }),
    /duplicated/,
  );
  assert.throws(
    () => createLineChartContract({ ...input, xAxis: { label: "Training size", unit: " " } }),
    /non-empty string/,
  );
});

test("pads constant domains without changing raw observations and names provenance in its summary", () => {
  const contract = createLineChartContract({
    ...input,
    provenance: "recorded-replay",
    series: [{ id: "constant", label: "Constant", points: [{ x: 5, y: 0.5 }] }],
  });
  assert.ok(contract.xDomain[0] < 5 && contract.xDomain[1] > 5);
  assert.ok(contract.yDomain[0] < 0.5 && contract.yDomain[1] > 0.5);
  assert.deepEqual(contract.series[0].points[0], { x: 5, y: 0.5 });
  assert.match(summarizeLineChart(contract), /recorded-replay/);
});
