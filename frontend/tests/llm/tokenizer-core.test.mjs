import test from "node:test";
import assert from "node:assert/strict";
import {
  buildContextVectors,
  compareContextVectors,
  cosineSimilarity,
  learnBpe,
  nearestContextTokens,
  rotateWithPosition,
  sinusoidalPosition,
  tokenize,
} from "../../src/lib/llm/tokenizer-core.mjs";

test("byte BPE learning is deterministic and records actual pair counts", () => {
  const first = learnBpe("banana bandana banana", 8);
  const second = learnBpe("banana bandana banana", 8);
  assert.deepEqual(first.merges, second.merges);
  assert.equal(first.merges[0].count, 6);
  assert.ok(first.merges.every((merge, rank) => merge.id === 256 + rank));
  assert.equal(first.steps.length, first.merges.length);
  assert.deepEqual(first.steps[0].merge, first.merges[0]);
  assert.equal(first.steps[0].topPairs[0].count, first.steps[0].merge.count);
  assert.ok(first.steps.every((step) => step.before.length > step.after.length));
  const finalTrace = first.steps.at(-1);
  assert.deepEqual(finalTrace.after.map(({ id, start, end }) => ({ id, start, end })),
    tokenize("banana bandana banana", first).map(({ id, start, end }) => ({ id, start, end })));
});

test("token IDs encode the original UTF-8 bytes and retain UTF-16 source spans", () => {
  const text = "A 🌐!";
  const model = learnBpe("A 🌐! A 🌐!", 0);
  const tokens = tokenize(text, model);
  assert.deepEqual(tokens.flatMap((token) => token.bytes), [...new TextEncoder().encode(text)]);
  const emojiPieces = tokens.filter((token) => token.byteStart >= 2 && token.byteEnd <= 6);
  assert.equal(emojiPieces.length, 4);
  assert.ok(emojiPieces.every((token) => token.start === 2 && token.end === 4));
  assert.equal(emojiPieces.every((token) => !token.isWholeUtf8), true);
});

test("BPE inference applies learned merges while preserving contiguous source coverage", () => {
  const model = learnBpe("banana banana", 8);
  const tokens = tokenize("banana", model);
  assert.ok(tokens.length < 6);
  assert.equal(tokens[0].start, 0);
  assert.equal(tokens.at(-1).end, 6);
  for (let index = 1; index < tokens.length; index += 1) {
    assert.equal(tokens[index - 1].end, tokens[index].start);
  }
});

test("bounded tokenizer rejects oversize input", () => {
  const model = learnBpe("small", 1);
  assert.throws(() => tokenize("x".repeat(513), model), /limit is 512/);
});

test("context vectors use observed radius-two counts and exact cosine values", () => {
  const vectors = buildContextVectors([{ id: 1 }, { id: 2 }, { id: 1 }, { id: 3 }], 1);
  assert.equal(vectors.get(1).get(2), 2);
  assert.equal(vectors.get(1).get(3), 1);
  assert.equal(cosineSimilarity(new Map([[1, 1], [2, 1]]), new Map([[1, 1]])), 1 / Math.sqrt(2));
  assert.deepEqual(nearestContextTokens(vectors, 1).map((entry) => entry.id), [2, 3]);
  assert.equal(cosineSimilarity(new Map(), new Map([[1, 1]])), 0);
  assert.deepEqual(compareContextVectors(new Map([[1, 1], [2, 1]]), new Map([[1, 1]])), {
    dot: 1,
    leftNorm: Math.sqrt(2),
    rightNorm: 1,
    cosine: 1 / Math.sqrt(2),
    euclidean: 1,
  });
});

test("sinusoidal position values match the stated even/odd formula", () => {
  assert.deepEqual(sinusoidalPosition(0, 4), [0, 1, 0, 1]);
  const values = sinusoidalPosition(3, 4);
  assert.equal(values[0], Math.sin(3));
  assert.equal(values[1], Math.cos(3));
  assert.equal(values[2], Math.sin(3 / 100));
  assert.equal(values[3], Math.cos(3 / 100));
  assert.throws(() => sinusoidalPosition(1, 3), /even integer/);
});

test("rotary position zero is identity and rotation preserves pair norms", () => {
  const input = [1, 2, -3, 4];
  assert.deepEqual(rotateWithPosition(input, 0), input);
  const output = rotateWithPosition(input, 7);
  for (let pair = 0; pair < input.length; pair += 2) {
    const before = input[pair] ** 2 + input[pair + 1] ** 2;
    const after = output[pair] ** 2 + output[pair + 1] ** 2;
    assert.ok(Math.abs(before - after) < 1e-10);
  }
});
