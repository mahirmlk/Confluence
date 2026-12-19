import test from "node:test";
import assert from "node:assert/strict";
import { lessons } from "../src/components/bench/lessons.ts";
import { experiments } from "../src/components/bench/experiments.ts";
import { checks } from "../src/components/bench/checks.ts";
const correct = [
  90, -1, 0.2, 1, 7, 6, 16, 75, 100, 0.1, 63, -3, 0.5, 5, 60, 18, 0.5, 1.5, 64,
  0.74, 50, 13, 2, 0, 0.6, 4096, 7, 65, 3, 3,
];
const expected = [
  0,
  -2,
  5,
  1,
  52.17031,
  54000 / 1010,
  3,
  0.81127812446,
  1,
  12.61,
  4.472007,
  -0 + 0.49753043,
  1,
  60,
  0,
  6,
  1,
  2,
  0,
  4.05224,
  Math.SQRT2,
  2.6206009,
  2,
  50,
  81.6626785,
  512,
  100,
  4,
  0,
  75,
];
const next = [
  24 / 2,
  4 * 6,
  2 - 4,
  (36 / 40) * 100,
  2 * 0.8 * 0.2 * 100,
  (90 / 180) * 100,
  18 / 6,
  1,
  0,
  12.25 - 6.25,
  -1.6 + 2.4,
  -0.5 * 0.25 * 2,
  3 * 0.25,
  (2 / 5) * 100,
  2,
  20 - 5,
  6 / 3,
  3 - 2,
  -16,
  10 * 0.8 ** 2,
  -4 * 0.5,
  2 * 1.5 ** 2,
  3,
  (3 + 9) / 2,
  50,
  4 * 256,
  (3 / 5) * 100,
  0,
  1,
  (6 / 8) * 100,
];
test("complete inventory", () => {
  assert.equal(new Set(lessons.map((l) => l.id)).size, 30);
  assert.equal(lessons.length, 30);
});
lessons.forEach((l, i) =>
  test(l.id, () => {
    const e = experiments[l.id],
      v = correct[i];
    assert.ok(e.goal(v));
    assert.ok(
      Math.abs(e.change(v)[0] - expected[i]) < 0.00001,
      String(e.change(v)[0]),
    );
    assert.ok(Math.abs(checks[l.id][1] - next[i]) < 1e-8);
    let solved = 0;
    for (let n = 0; n <= Math.round((e.max - e.min) / e.step); n++) {
      const x = +(e.min + n * e.step).toFixed(6);
      if (e.goal(x)) solved++;
      e.change(x).forEach((y, j) => {
        if (!Number.isFinite(y))
          assert.ok(
            x === 0 &&
              (l.id === "span-bases" ||
                (l.id === "agent-evaluation" && j === 1)),
          );
      });
    }
    assert.ok(solved > 0);
  }),
);
