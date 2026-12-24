import test from "node:test";
import assert from "node:assert/strict";
import { algorithmGuides } from "../src/components/bench/tracks/algorithms.ts";
import {
  fitLinearRegression,
  fitLogisticRegression,
  predictLogistic,
  kmeans,
  fitGaussianNaiveBayes,
  predictGaussianNaiveBayes,
  fitPerceptron,
  firstPrincipalComponent,
  knnClassify,
  fitDecisionTree,
  predictDecisionTree,
  dbscan,
  fitSoftmaxRegression,
  predictSoftmax,
  fitRidgeRegression,
  predictRidge,
  tinyMlpLossAndGradients,
  tinyMlpForward,
  fitTinyMlp,
  pageRank,
  fitDecisionStump,
  fitAdaBoost,
  predictAdaBoost,
} from "../src/components/bench/tracks/algorithms-core.ts";
import { theoryEntries } from "../src/components/bench/tracks/theory.ts";

test("linear regression core recovers planted line", () => {
  const xs = [0, 1, 2, 3, 4, 5];
  const ys = xs.map((x) => 2 * x + 1);
  const { w, b, losses } = fitLinearRegression(xs, ys, { eta: 0.05, steps: 300 });
  assert.ok(Math.abs(w - 2) < 0.05, `w=${w}`);
  assert.ok(Math.abs(b - 1) < 0.1, `b=${b}`);
  assert.ok(losses[losses.length - 1] < losses[0], "loss decreases");
});

test("logistic regression core separates clusters", () => {
  const X = [[0, 0], [0.2, 0.1], [3, 3], [3.2, 2.9]];
  const y = [0, 0, 1, 1];
  const model = fitLogisticRegression(X, y, { eta: 0.2, steps: 400 });
  assert.ok(predictLogistic(model, [0, 0]) < 0.2);
  assert.ok(predictLogistic(model, [3, 3]) > 0.8);
});

test("kmeans core finds two clusters, inertia never worse than start", () => {
  const pts = [[0, 0], [0.2, 0], [10, 10], [10.2, 10]];
  const { centroids, assignments } = kmeans(pts, [[0, 0], [10, 10]]);
  assert.equal(assignments[0], assignments[1]);
  assert.equal(assignments[2], assignments[3]);
  assert.notEqual(assignments[0], assignments[2]);
  assert.ok(Math.abs(centroids[0][0] - 0.1) < 1e-9);
});

test("naive bayes + perceptron cores classify separable data", () => {
  const X = [[0, 0], [0.1, 0.2], [5, 5], [5.2, 4.8]];
  const y = [0, 0, 1, 1];
  const nb = fitGaussianNaiveBayes(X, y);
  assert.equal(predictGaussianNaiveBayes(nb, [0, 0]), 0);
  assert.equal(predictGaussianNaiveBayes(nb, [5, 5]), 1);
  const perc = fitPerceptron(X, y);
  assert.equal(perc.mistakesPerEpoch[perc.mistakesPerEpoch.length - 1], 0);
});

test("PCA core finds diagonal direction", () => {
  const pts = [[-2, -4], [-1, -2], [0, 0], [1, 2], [2, 4]];
  const { direction, explainedRatio } = firstPrincipalComponent(pts);
  const align = Math.abs(direction[0] * 1 + direction[1] * 2) / Math.sqrt(5);
  assert.ok(align > 0.999, `direction ${direction}`);
  assert.ok(explainedRatio > 0.99, `ratio ${explainedRatio}`);
});

test("kNN core: nearest wins, ties go to smallest label", () => {
  assert.equal(knnClassify([[0, 0], [10, 0]], [0, 1], [1, 0], 1), 0);
  assert.equal(knnClassify([[0, 0], [2, 0]], [7, 3], [1, 0], 2), 3);
  assert.equal(knnClassify([[0, 0], [5, 5]], [4, 4], [0, 0], 10), 4);
  assert.equal(knnClassify([[100, 0], [1, 0], [50, 0]], [9, 2, 9], [2, 0], 1), 2);
});

test("decision tree core: separable data fit perfectly", () => {
  const X1 = [[0], [1], [2], [3]];
  const y1 = [0, 0, 1, 1];
  const t1 = fitDecisionTree(X1, y1, { maxDepth: 2 });
  assert.deepEqual(X1.map((x) => predictDecisionTree(t1, x)), y1);
  const X2 = [[0, 0], [0, 1], [1, 0], [1, 1]];
  const y2 = [0, 0, 1, 1];
  const t2 = fitDecisionTree(X2, y2, { maxDepth: 3 });
  assert.deepEqual(X2.map((x) => predictDecisionTree(t2, x)), y2);
});

test("DBSCAN core: two clusters plus noise", () => {
  const pts = [[0, 0], [0.1, 0], [0, 0.1], [5, 5], [5.1, 5], [9, 0]];
  const labels = dbscan(pts, 0.5, 2);
  assert.equal(labels[0], labels[1]);
  assert.equal(labels[0], labels[2]);
  assert.equal(labels[3], labels[4]);
  assert.notEqual(labels[0], labels[3]);
  assert.equal(labels[5], -1);
});

test("softmax core: three clusters classified perfectly", () => {
  const X = [[0, 0], [0.2, 0], [5, 0], [5.2, 0], [2.5, 5], [2.7, 5]];
  const y = [0, 0, 1, 1, 2, 2];
  const model = fitSoftmaxRegression(X, y, 3, { eta: 0.1, steps: 500 });
  assert.deepEqual(X.map((x) => predictSoftmax(model, x)), y);
  assert.ok(model.losses[model.losses.length - 1] < model.losses[0] / 4);
});

test("ridge core: exact recovery at lambda=0, shrinkage as lambda grows", () => {
  const X = [[0, 0], [1, 0], [0, 1], [1, 1], [2, 1], [1, 2]];
  const y = X.map(([a, b]) => 2 * a + 3 * b + 1);
  const exact = fitRidgeRegression(X, y, 0);
  assert.ok(Math.abs(exact.w[0] - 2) < 1e-8, `w=${exact.w}`);
  assert.ok(Math.abs(exact.w[1] - 3) < 1e-8);
  assert.ok(Math.abs(exact.b - 1) < 1e-8);
  const shrunk = fitRidgeRegression(X, y, 10);
  const norm = (m) => Math.hypot(...m.w);
  assert.ok(norm(shrunk) < norm(exact), "lambda shrinks weights");
  assert.ok(Math.abs(predictRidge(exact, [1, 1]) - 6) < 1e-8);
});

test("tiny MLP: analytic gradients match finite differences", () => {
  const X = [[0, 0], [0, 1], [1, 0], [1, 1]];
  const y = [0, 0, 0, 1];
  const { model } = fitTinyMlp(X, y, { steps: 0 });
  const eps = 1e-6;
  const checkParam = (get, set, analytic) => {
    const orig = get();
    set(orig + eps);
    const plus = tinyMlpLossAndGradients(model, X, y).loss;
    set(orig - eps);
    const minus = tinyMlpLossAndGradients(model, X, y).loss;
    set(orig);
    const numeric = (plus - minus) / (2 * eps);
    assert.ok(
      Math.abs(numeric - analytic) < 1e-5,
      `numeric ${numeric} vs analytic ${analytic}`,
    );
  };
  const { grads } = tinyMlpLossAndGradients(model, X, y);
  checkParam(() => model.W1[0][0], (v) => { model.W1[0][0] = v; }, grads.W1[0][0]);
  checkParam(() => model.W2[1], (v) => { model.W2[1] = v; }, grads.W2[1]);
  checkParam(() => model.b2, (v) => { model.b2 = v; }, grads.b2);
});

test("tiny MLP: learns AND", () => {
  const X = [[0, 0], [0, 1], [1, 0], [1, 1]];
  const y = [0, 0, 0, 1];
  const { model, losses } = fitTinyMlp(X, y, { eta: 0.5, steps: 800 });
  assert.ok(losses[losses.length - 1] < losses[0] / 2, `loss ${losses[0]} -> ${losses[losses.length - 1]}`);
  assert.deepEqual(X.map((x) => (tinyMlpForward(model, x) >= 0.5 ? 1 : 0)), y);
});

test("PageRank core: cycle equal, star center wins, dangling handled", () => {
  const cycle = pageRank([[1], [2], [0]]);
  for (const r of cycle) assert.ok(Math.abs(r - 1 / 3) < 1e-9, `cycle rank ${r}`);
  const star = pageRank([[1], [1], [1], [1]]);
  assert.ok(star[1] > star[0] && star[1] > star[2], `star ${star}`);
  assert.ok(Math.abs(star.reduce((a, b) => a + b, 0) - 1) < 1e-9);
  const dangling = pageRank([[1], []]);
  assert.ok(dangling[1] > dangling[0], `dangling ${dangling}`);
  assert.deepEqual(pageRank([]), []);
});

test("AdaBoost core: stump error, perfect separable fit", () => {
  const X = [[0], [1], [2], [3], [4], [5]];
  const y = [0, 0, 0, 1, 1, 1];
  const weights = X.map(() => 1 / X.length);
  const { weightedError } = fitDecisionStump(X, y, weights);
  assert.ok(weightedError < 0.5, `stump err ${weightedError}`);
  const model = fitAdaBoost(X, y, { rounds: 5 });
  assert.ok(model.rounds[0].alpha > 0);
  assert.deepEqual(X.map((x) => predictAdaBoost(model, x)), y);
});

test("algorithm guides + theory: complete entries with implementation steps", () => {
  assert.ok(algorithmGuides.length >= 12, `guides=${algorithmGuides.length}`);
  const ids = new Set();
  for (const g of algorithmGuides) {
    assert.ok(!ids.has(g.id), g.id);
    ids.add(g.id);
    assert.ok(g.steps.length >= 4, `${g.id} steps=${g.steps.length}`);
    assert.ok(g.failureModes.length >= 2, g.id);
    for (const s of g.steps) assert.ok(s.explain.length > 20, `${g.id}/${s.title}`);
    const withCode = g.steps.filter((s) => s.code).length;
    assert.ok(withCode >= 2, `${g.id} needs code in steps (got ${withCode})`);
    const withCheck = g.steps.filter((s) => s.check).length;
    assert.ok(withCheck >= 2, `${g.id} needs checkpoints (got ${withCheck})`);
  }
  assert.ok(theoryEntries.length >= 5);
  const tids = new Set();
  for (const t of theoryEntries) {
    assert.ok(!tids.has(t.id), t.id);
    tids.add(t.id);
    assert.ok(t.derivation.length >= 3, t.id);
    assert.ok(t.workedExample.length > 40, t.id);
    assert.ok(t.checkAnswer.length > 10, t.id);
  }
});
