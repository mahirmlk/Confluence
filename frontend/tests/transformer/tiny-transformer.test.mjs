import test from "node:test";
import assert from "node:assert/strict";
import { MODEL_PROVENANCE, runTinyTransformer } from "../../src/lib/transformer/tiny-transformer.ts";

const sum = (values) => values.reduce((total, value) => total + value, 0);

test("token IDs and UTF-16 offsets correspond to the actual input text", () => {
  const result = runTinyTransformer("the cat.");
  assert.deepEqual(result.tokens.map(({ text, id, start, end }) => ({ text, id, start, end })), [
    { text: "[BOS]", id: 0, start: 0, end: 0 },
    { text: "the", id: 2, start: 0, end: 3 },
    { text: "cat", id: 3, start: 4, end: 7 },
    { text: ".", id: 7, start: 7, end: 8 },
  ]);
  const unknown = runTinyTransformer("café cat");
  assert.equal(unknown.tokens[1].id, 1);
  assert.equal("café cat".slice(unknown.tokens[1].start, unknown.tokens[1].end), "café");
});

test("causal mask removes future keys and each softmax row sums to one", () => {
  const result = runTinyTransformer("the cat sat on");
  for (const head of result.heads) {
    for (let query = 0; query < result.tokens.length; query += 1) {
      assert.deepEqual(head.scores[query].slice(query + 1), Array(result.tokens.length - query - 1).fill(null));
      assert.deepEqual(head.weights[query].slice(query + 1), Array(result.tokens.length - query - 1).fill(0));
      assert.ok(Math.abs(sum(head.weights[query]) - 1) < 1e-12);
    }
  }
});

test("adding future tokens cannot change earlier block representations", () => {
  const prefix = runTinyTransformer("the cat");
  const extended = runTinyTransformer("the cat sat");
  assert.deepEqual(extended.output.slice(0, prefix.output.length), prefix.output);
  for (let head = 0; head < prefix.heads.length; head += 1) {
    assert.deepEqual(extended.heads[head].weights.slice(0, prefix.tokens.length).map((row) => row.slice(0, prefix.tokens.length)), prefix.heads[head].weights);
  }
});

test("forward stages have bounded shapes and a normalized next-token distribution", () => {
  const result = runTinyTransformer("the cat sat");
  const rows = result.tokens.length;
  assert.equal(result.input.length, rows);
  for (const matrix of [result.input, result.queries, result.keys, result.values, result.attentionOutput, result.afterAttention, result.mlpPreActivation, result.mlpActivation, result.output]) {
    assert.equal(matrix.length, rows);
    assert.ok(matrix.every((row) => row.length === 4 && row.every(Number.isFinite)));
  }
  assert.equal(result.heads.length, 2);
  assert.equal(result.logits.length, 6);
  assert.ok(result.probabilities.every((value) => value > 0 && value < 1));
  assert.ok(Math.abs(sum(result.probabilities) - 1) < 1e-12);
});

test("teaching weights produce reproducible observable tensors", () => {
  const first = runTinyTransformer("the cat");
  const second = runTinyTransformer("the cat");
  assert.deepEqual(first, second);
  assert.match(MODEL_PROVENANCE, /not pretrained and not trained/);
});

test("input length and type limits reject oversized work", () => {
  assert.throws(() => runTinyTransformer("the cat sat on mat the cat sat"), /limited to 7 text tokens/);
  assert.throws(() => runTinyTransformer("x".repeat(121)), /limited to 120 characters/);
  assert.throws(() => runTinyTransformer(null), /must be text/);
  assert.throws(() => runTinyTransformer("  "), /at least one token/);
});
