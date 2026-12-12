import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { runTinyTransformer } from "../../src/lib/transformer/tiny-transformer.ts";

test("fixture attention rows are valid distributions over allowed positions only", () => {
  const result = runTinyTransformer("the cat sat");
  assert.equal(result.tokens.length, 4);
  for (const head of result.heads) {
    head.weights.forEach((row, rowIndex) => {
      const sum = row.reduce((total, value) => total + value, 0);
      assert.ok(Math.abs(sum - 1) <= 1e-9, `row ${rowIndex} weights sum to ${sum}`);
      row.forEach((weight, columnIndex) => {
        if (columnIndex > rowIndex) {
          assert.equal(head.scores[rowIndex][columnIndex], null, "future scores must be masked");
          assert.equal(weight, 0, "future weights must be exactly zero");
        } else {
          assert.ok(Number.isFinite(head.scores[rowIndex][columnIndex]), "allowed scores must be finite");
          assert.ok(weight >= 0 && weight <= 1);
        }
      });
    });
  }
});

test("the two fixture heads disagree on the last query (multi-head demo premise)", () => {
  const result = runTinyTransformer("the cat sat");
  const argmax = (row) => row.indexOf(Math.max(...row));
  const head1Last = argmax(result.heads[0].weights.at(-1));
  const head2Last = argmax(result.heads[1].weights.at(-1));
  assert.notEqual(head1Last, head2Last, "challenge copy claims the heads disagree on the default prompt");
});

test("out-of-bounds prompts are rejected instead of silently truncated", () => {
  assert.throws(() => runTinyTransformer("the cat sat on the mat today now please"), /limited to 7/);
});

test("attention paper page computes from the shared fixture and cites the primary source", () => {
  const component = fs.readFileSync(new URL("../../src/app/research/attention/AttentionPaper.tsx", import.meta.url), "utf8");
  const page = fs.readFileSync(new URL("../../src/app/research/attention/page.tsx", import.meta.url), "utf8");
  assert.match(component, /runTinyTransformer\(prompt\)/u);
  assert.match(component, /"generate|runTinyTransformer/u);
  assert.match(component, /https:\/\/arxiv\.org\/abs\/1706\.03762/u);
  assert.match(component, /not a replication|No training and no benchmark replication/u);
  assert.match(component, /Attention\(Q, K, V\) = softmax\(QKᵀ \/ √dₖ \+ mask\) · V/u);
  assert.match(component, /\/labs\/transformer/u);
  assert.match(page, /AttentionPaper/u);
  assert.doesNotMatch(component, /pretrained|training (run|loss) improved/u);
});
