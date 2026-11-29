import assert from "node:assert/strict";
import test from "node:test";
import {
  LESSON_PROGRESS_KEY,
  LOGISTIC_LESSON_ID,
  classifyAtThreshold,
  clearLessonProgress,
  createSigmoidArtifact,
  emptyLessonProgress,
  gradeSigmoidAnswer,
  makeSigmoidCurve,
  readLessonProgress,
  recordLessonAttempt,
  sigmoid,
  validateLessonProgress,
  writeLessonProgress,
} from "../../src/lib/learn/sigmoid-lesson.mjs";

function memoryStorage(initial = null) {
  const values = new Map(initial === null ? [] : [[LESSON_PROGRESS_KEY, initial]]);
  return {
    getItem: (key) => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, value),
    removeItem: (key) => values.delete(key),
  };
}

test("sigmoid matches known values and remains stable at bounded extremes", () => {
  assert.equal(sigmoid(0), 0.5);
  assert.ok(Math.abs(sigmoid(1) - 0.7310585786300049) < 1e-14);
  assert.ok(sigmoid(-12) > 0 && sigmoid(-12) < 0.001);
  assert.ok(sigmoid(12) < 1 && sigmoid(12) > 0.999);
  assert.throws(() => sigmoid(12.01), RangeError);
  assert.throws(() => sigmoid(Number.NaN), RangeError);
});

test("threshold changes a decision without changing the computed probability", () => {
  const low = classifyAtThreshold(1, 0.5);
  const high = classifyAtThreshold(1, 0.8);
  assert.equal(low.predictedClass, 1);
  assert.equal(high.predictedClass, 0);
  assert.equal(low.probability, high.probability);
  assert.throws(() => classifyAtThreshold(0, 1.01), RangeError);
});

test("export artifact contains this calculation and explicit formula-only limitations", () => {
  const artifact = createSigmoidArtifact(1, 0.8);
  assert.equal(artifact.schema, "confluence.learn.sigmoid.v1");
  assert.deepEqual(artifact.inputs, { score: 1, threshold: 0.8 });
  assert.equal(artifact.outputs.probability, sigmoid(1));
  assert.equal(artifact.outputs.predictedClass, 0);
  assert.equal(artifact.mode, "live computation");
  assert.match(artifact.limitations.join(" "), /No fitted model or dataset/);
  assert.throws(() => createSigmoidArtifact(100, 0.5), RangeError);
});

test("curve contains bounded monotone sigmoid values with stable point count", () => {
  const curve = makeSigmoidCurve(65);
  assert.equal(curve.length, 65);
  assert.equal(curve[0].score, -8);
  assert.equal(curve.at(-1).score, 8);
  assert.ok(curve.every((point, index) => point.probability > 0 && point.probability < 1
    && (index === 0 || point.probability > curve[index - 1].probability)));
  assert.throws(() => makeSigmoidCurve(2), RangeError);
  assert.throws(() => makeSigmoidCurve(202), RangeError);
});

test("challenge grades within tolerance and rejects invalid values", () => {
  const exact = gradeSigmoidAnswer("0.7310586");
  assert.equal(exact.valid, true);
  assert.equal(exact.correct, true);
  assert.equal(gradeSigmoidAnswer("0.5").correct, false);
  assert.equal(gradeSigmoidAnswer(0.731).valid, false);
  assert.equal(gradeSigmoidAnswer("").valid, false);
  assert.equal(gradeSigmoidAnswer("Infinity").valid, false);
  assert.equal(gradeSigmoidAnswer("1.2").valid, false);
});

test("versioned local progress records attempts and completion", () => {
  const storage = memoryStorage();
  const loaded = readLessonProgress(storage);
  assert.equal(loaded.status, "empty");
  const attempted = recordLessonAttempt(loaded.progress, false, "2026-11-28T00:00:00.000Z");
  assert.equal(attempted.attemptsByModule[LOGISTIC_LESSON_ID], 1);
  assert.equal(attempted.completedModules.length, 0);
  const completed = recordLessonAttempt(attempted, true, "2026-11-28T00:01:00.000Z");
  assert.deepEqual(completed.completedModules, [LOGISTIC_LESSON_ID]);
  assert.equal(writeLessonProgress(storage, completed), true);
  assert.equal(readLessonProgress(storage).status, "loaded");
  assert.deepEqual(readLessonProgress(storage).progress, completed);
  assert.equal(validateLessonProgress(completed), true);
  assert.equal(clearLessonProgress(storage), true);
  assert.equal(readLessonProgress(storage).status, "empty");
});

test("invalid, stale, or inaccessible local progress is never trusted or overwritten", () => {
  const corrupt = memoryStorage(JSON.stringify({ ...emptyLessonProgress(), version: 99 }));
  assert.equal(readLessonProgress(corrupt).status, "corrupt");
  const malformed = { ...emptyLessonProgress(), attemptsByModule: { unexpected: 1 } };
  assert.equal(validateLessonProgress(malformed), false);
  assert.equal(validateLessonProgress({ ...emptyLessonProgress(), injected: "ignored?" }), false);
  assert.equal(validateLessonProgress({ ...emptyLessonProgress(), completedModules: [LOGISTIC_LESSON_ID] }), false);
  assert.equal(validateLessonProgress({ ...emptyLessonProgress(), attemptsByModule: { [LOGISTIC_LESSON_ID]: 1 } }), false);
  assert.equal(writeLessonProgress(corrupt, malformed), false);
  assert.throws(() => recordLessonAttempt(malformed, true), TypeError);
  const unavailable = {
    getItem: () => { throw new Error("storage denied"); },
    setItem: () => { throw new Error("storage denied"); },
    removeItem: () => { throw new Error("storage denied"); },
  };
  assert.equal(readLessonProgress(unavailable).status, "unavailable");
  assert.equal(writeLessonProgress(unavailable, emptyLessonProgress()), false);
  assert.equal(clearLessonProgress(unavailable), false);
});
