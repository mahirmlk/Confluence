// From-scratch algorithm cores used by the lab bench "Algorithms from scratch"
// track. Pure, dependency-free, and unit-tested (lab-tracks test).
// Each function is intentionally small enough to read top-to-bottom.

export type LabeledPoint = { x: number; y: number; label: number };

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

/** Full-batch gradient descent for y = w*x + b under MSE loss. */
export function fitLinearRegression(
  xs: number[],
  ys: number[],
  opts: { eta?: number; steps?: number } = {},
): { w: number; b: number; losses: number[] } {
  const eta = opts.eta ?? 0.05;
  const steps = opts.steps ?? 200;
  const n = xs.length;
  let w = 0;
  let b = 0;
  const losses: number[] = [];
  for (let s = 0; s < steps; s++) {
    let gw = 0;
    let gb = 0;
    let loss = 0;
    for (let i = 0; i < n; i++) {
      const err = w * xs[i] + b - ys[i];
      gw += err * xs[i];
      gb += err;
      loss += err * err;
    }
    losses.push(loss / n);
    w -= eta * ((2 / n) * gw);
    b -= eta * ((2 / n) * gb);
  }
  return { w, b, losses };
}

/** Full-batch gradient descent for binary logistic regression p = sigmoid(w.x + b). */
export function fitLogisticRegression(
  X: number[][],
  y: number[],
  opts: { eta?: number; steps?: number } = {},
): { w: number[]; b: number; losses: number[] } {
  const eta = opts.eta ?? 0.1;
  const steps = opts.steps ?? 300;
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const w = new Array<number>(d).fill(0);
  let b = 0;
  const losses: number[] = [];
  for (let s = 0; s < steps; s++) {
    const gw = new Array<number>(d).fill(0);
    let gb = 0;
    let loss = 0;
    for (let i = 0; i < n; i++) {
      let z = b;
      for (let j = 0; j < d; j++) z += w[j] * X[i][j];
      const p = sigmoid(z);
      const err = p - y[i];
      for (let j = 0; j < d; j++) gw[j] += err * X[i][j];
      gb += err;
      const pc = Math.min(1 - 1e-15, Math.max(1e-15, p));
      loss += -(y[i] * Math.log(pc) + (1 - y[i]) * Math.log(1 - pc));
    }
    losses.push(loss / n);
    for (let j = 0; j < d; j++) w[j] -= eta * (gw[j] / n);
    b -= eta * (gb / n);
  }
  return { w, b, losses };
}

export function predictLogistic(
  model: { w: number[]; b: number },
  x: number[],
): number {
  let z = model.b;
  for (let j = 0; j < x.length; j++) z += model.w[j] * x[j];
  return sigmoid(z);
}

/** Lloyd's k-means with caller-supplied initial centroids (deterministic). */
export function kmeans(
  points: number[][],
  initialCentroids: number[][],
  opts: { iterations?: number } = {},
): { centroids: number[][]; assignments: number[]; inertia: number } {
  const iterations = opts.iterations ?? 100;
  const k = initialCentroids.length;
  let centroids = initialCentroids.map((c) => [...c]);
  const assignments = new Array<number>(points.length).fill(0);
  for (let it = 0; it < iterations; it++) {
    let changed = false;
    for (let i = 0; i < points.length; i++) {
      let best = 0;
      let bestDist = Infinity;
      for (let c = 0; c < k; c++) {
        let dist = 0;
        for (let j = 0; j < points[i].length; j++) {
          const diff = points[i][j] - centroids[c][j];
          dist += diff * diff;
        }
        if (dist < bestDist) {
          bestDist = dist;
          best = c;
        }
      }
      if (assignments[i] !== best) {
        assignments[i] = best;
        changed = true;
      }
    }
    const sums = centroids.map(() => new Array<number>(points[0]?.length ?? 0).fill(0));
    const counts = new Array<number>(k).fill(0);
    for (let i = 0; i < points.length; i++) {
      counts[assignments[i]]++;
      for (let j = 0; j < points[i].length; j++) sums[assignments[i]][j] += points[i][j];
    }
    centroids = centroids.map((c, ci) =>
      counts[ci] === 0 ? c : sums[ci].map((s) => s / counts[ci]),
    );
    if (!changed && it > 0) break;
  }
  let inertia = 0;
  for (let i = 0; i < points.length; i++) {
    for (let j = 0; j < points[i].length; j++) {
      const diff = points[i][j] - centroids[assignments[i]][j];
      inertia += diff * diff;
    }
  }
  return { centroids, assignments, inertia };
}

/** Gaussian naive Bayes: per-class feature means/variances + priors. */
export function fitGaussianNaiveBayes(X: number[][], y: number[]) {
  const classes = [...new Set(y)].sort((a, b) => a - b);
  const d = X[0]?.length ?? 0;
  const stats = new Map<number, { prior: number; mean: number[]; variance: number[] }>();
  for (const cls of classes) {
    const rows = X.filter((_, i) => y[i] === cls);
    const mean = new Array<number>(d).fill(0);
    for (const row of rows) for (let j = 0; j < d; j++) mean[j] += row[j];
    for (let j = 0; j < d; j++) mean[j] /= rows.length;
    const variance = new Array<number>(d).fill(0);
    for (const row of rows)
      for (let j = 0; j < d; j++) variance[j] += (row[j] - mean[j]) ** 2;
    for (let j = 0; j < d; j++) variance[j] = Math.max(1e-9, variance[j] / rows.length);
    stats.set(cls, { prior: rows.length / X.length, mean, variance });
  }
  return { classes, stats };
}

export function predictGaussianNaiveBayes(
  model: ReturnType<typeof fitGaussianNaiveBayes>,
  x: number[],
): number {
  let best = model.classes[0];
  let bestLog = -Infinity;
  for (const cls of model.classes) {
    const s = model.stats.get(cls)!;
    let logp = Math.log(s.prior);
    for (let j = 0; j < x.length; j++) {
      const v = s.variance[j];
      logp += -0.5 * Math.log(2 * Math.PI * v) - ((x[j] - s.mean[j]) ** 2) / (2 * v);
    }
    if (logp > bestLog) {
      bestLog = logp;
      best = cls;
    }
  }
  return best;
}

/** Classic perceptron (labels 0/1 mapped to -1/+1 internally). */
export function fitPerceptron(
  X: number[][],
  y: number[],
  opts: { eta?: number; epochs?: number } = {},
): { w: number[]; b: number; mistakesPerEpoch: number[] } {
  const eta = opts.eta ?? 1;
  const epochs = opts.epochs ?? 50;
  const d = X[0]?.length ?? 0;
  const w = new Array<number>(d).fill(0);
  let b = 0;
  const mistakesPerEpoch: number[] = [];
  const sign = (v: number) => (v === 1 ? 1 : -1);
  for (let e = 0; e < epochs; e++) {
    let mistakes = 0;
    for (let i = 0; i < X.length; i++) {
      let z = b;
      for (let j = 0; j < d; j++) z += w[j] * X[i][j];
      const pred = z >= 0 ? 1 : 0;
      if (pred !== y[i]) {
        mistakes++;
        const delta = eta * sign(y[i]);
        for (let j = 0; j < d; j++) w[j] += delta * X[i][j];
        b += delta;
      }
    }
    mistakesPerEpoch.push(mistakes);
    if (mistakes === 0) break;
  }
  return { w, b, mistakesPerEpoch };
}

/**
 * First principal component of 2D points by power iteration on the
 * 2x2 covariance matrix. Returns unit direction + explained variance ratio.
 */
export function firstPrincipalComponent(points: number[][]): {
  direction: [number, number];
  explainedRatio: number;
  mean: [number, number];
} {
  const n = points.length;
  const mean: [number, number] = [0, 0];
  for (const p of points) {
    mean[0] += p[0];
    mean[1] += p[1];
  }
  mean[0] /= n;
  mean[1] /= n;
  let c00 = 0;
  let c01 = 0;
  let c11 = 0;
  for (const p of points) {
    const dx = p[0] - mean[0];
    const dy = p[1] - mean[1];
    c00 += dx * dx;
    c01 += dx * dy;
    c11 += dy * dy;
  }
  c00 /= n;
  c01 /= n;
  c11 /= n;
  let v: [number, number] = [1, 0.001];
  for (let it = 0; it < 200; it++) {
    const nv: [number, number] = [c00 * v[0] + c01 * v[1], c01 * v[0] + c11 * v[1]];
    const norm = Math.hypot(nv[0], nv[1]) || 1;
    v = [nv[0] / norm, nv[1] / norm];
  }
  const lambda1 = v[0] * (c00 * v[0] + c01 * v[1]) + v[1] * (c01 * v[0] + c11 * v[1]);
  const trace = c00 + c11;
  return {
    direction: v,
    explainedRatio: trace > 0 ? lambda1 / trace : 0,
    mean,
  };
}

/** k-nearest-neighbour classification; vote ties go to the smallest label. */
export function knnClassify(
  points: number[][],
  labels: number[],
  query: number[],
  k: number,
): number {
  const ranked = points
    .map((p, i) => ({
      i,
      d2: p.reduce((s, v, j) => s + (v - query[j]) ** 2, 0),
    }))
    .sort((a, b) => a.d2 - b.d2)
    .slice(0, Math.max(1, Math.min(k, points.length)));
  const votes = new Map<number, number>();
  for (const r of ranked) votes.set(labels[r.i], (votes.get(labels[r.i]) ?? 0) + 1);
  let best = Infinity;
  let bestCount = -1;
  for (const [label, count] of votes) {
    if (count > bestCount || (count === bestCount && label < best)) {
      best = label;
      bestCount = count;
    }
  }
  return best;
}

export type TreeNode = {
  prediction: number;
  feature?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
};

function majorityLabel(labels: number[]): number {
  const counts = new Map<number, number>();
  for (const l of labels) counts.set(l, (counts.get(l) ?? 0) + 1);
  let best = Infinity;
  let bestCount = -1;
  for (const [label, count] of counts) {
    if (count > bestCount || (count === bestCount && label < best)) {
      best = label;
      bestCount = count;
    }
  }
  return best;
}

function giniOf(labels: number[]): number {
  if (labels.length === 0) return 0;
  const counts = new Map<number, number>();
  for (const l of labels) counts.set(l, (counts.get(l) ?? 0) + 1);
  let impurity = 1;
  for (const c of counts.values()) {
    const p = c / labels.length;
    impurity -= p * p;
  }
  return impurity;
}

/** Greedy decision-tree classifier using Gini impurity and midpoint splits. */
export function fitDecisionTree(
  X: number[][],
  y: number[],
  opts: { maxDepth?: number; minSamplesSplit?: number } = {},
): TreeNode {
  const maxDepth = opts.maxDepth ?? 3;
  const minSamplesSplit = opts.minSamplesSplit ?? 2;
  const d = X[0]?.length ?? 0;
  function build(indices: number[], depth: number): TreeNode {
    const labels = indices.map((i) => y[i]);
    const prediction = majorityLabel(labels);
    if (
      depth >= maxDepth ||
      indices.length < minSamplesSplit ||
      new Set(labels).size === 1
    ) {
      return { prediction };
    }
    const parentGini = giniOf(labels);
    let best: { feature: number; threshold: number; score: number } | null = null;
    for (let f = 0; f < d; f++) {
      const values = [...new Set(indices.map((i) => X[i][f]))].sort((a, b) => a - b);
      for (let v = 0; v + 1 < values.length; v++) {
        const threshold = (values[v] + values[v + 1]) / 2;
        const leftLabels = indices.filter((i) => X[i][f] <= threshold).map((i) => y[i]);
        const rightLabels = indices.filter((i) => X[i][f] > threshold).map((i) => y[i]);
        if (leftLabels.length === 0 || rightLabels.length === 0) continue;
        const score =
          (leftLabels.length * giniOf(leftLabels) +
            rightLabels.length * giniOf(rightLabels)) /
          indices.length;
        if (!best || score < best.score) best = { feature: f, threshold, score };
      }
    }
    if (!best || best.score >= parentGini - 1e-12) return { prediction };
    const leftIdx = indices.filter((i) => X[i][best!.feature] <= best!.threshold);
    const rightIdx = indices.filter((i) => X[i][best!.feature] > best!.threshold);
    return {
      prediction,
      feature: best.feature,
      threshold: best.threshold,
      left: build(leftIdx, depth + 1),
      right: build(rightIdx, depth + 1),
    };
  }
  return build(
    X.map((_, i) => i),
    0,
  );
}

export function predictDecisionTree(node: TreeNode, x: number[]): number {
  let current: TreeNode | undefined = node;
  while (current?.feature !== undefined && current.left && current.right) {
    current =
      x[current.feature] <= current.threshold! ? current.left : current.right;
  }
  return current?.prediction ?? node.prediction;
}

/** DBSCAN density clustering; noise points are labelled -1. */
export function dbscan(points: number[][], eps: number, minSamples: number): number[] {
  const n = points.length;
  const labels = new Array<number>(n).fill(-2); // -2 unvisited, -1 noise
  const neighborsOf = (i: number) =>
    points
      .map((p, j) => j)
      .filter((j) => points[i].reduce((s, v, c) => s + (v - points[j][c]) ** 2, 0) <= eps * eps);
  let cluster = 0;
  for (let i = 0; i < n; i++) {
    if (labels[i] !== -2) continue;
    const neighbors = neighborsOf(i);
    if (neighbors.length < minSamples) {
      labels[i] = -1;
      continue;
    }
    labels[i] = cluster;
    const stack = [...neighbors];
    while (stack.length > 0) {
      const j = stack.pop()!;
      if (labels[j] === -1) labels[j] = cluster;
      if (labels[j] !== -2) continue;
      labels[j] = cluster;
      const jNeighbors = neighborsOf(j);
      if (jNeighbors.length >= minSamples) stack.push(...jNeighbors);
    }
    cluster++;
  }
  return labels.map((l) => (l === -2 ? -1 : l));
}

/** Multinomial logistic (softmax) regression by full-batch gradient descent. */
export function fitSoftmaxRegression(
  X: number[][],
  y: number[],
  numClasses: number,
  opts: { eta?: number; steps?: number } = {},
): { W: number[][]; b: number[]; losses: number[] } {
  const eta = opts.eta ?? 0.1;
  const steps = opts.steps ?? 300;
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const W = Array.from({ length: d }, () => new Array<number>(numClasses).fill(0));
  const b = new Array<number>(numClasses).fill(0);
  const losses: number[] = [];
  for (let s = 0; s < steps; s++) {
    const gW = Array.from({ length: d }, () => new Array<number>(numClasses).fill(0));
    const gb = new Array<number>(numClasses).fill(0);
    let loss = 0;
    for (let i = 0; i < n; i++) {
      const scores = new Array<number>(numClasses).fill(0);
      for (let c = 0; c < numClasses; c++) {
        let z = b[c];
        for (let j = 0; j < d; j++) z += X[i][j] * W[j][c];
        scores[c] = z;
      }
      const mx = Math.max(...scores);
      const exps = scores.map((z) => Math.exp(z - mx));
      const sum = exps.reduce((a, v) => a + v, 0);
      const probs = exps.map((v) => v / sum);
      loss += -Math.log(Math.max(1e-15, probs[y[i]]));
      for (let c = 0; c < numClasses; c++) {
        const err = probs[c] - (y[i] === c ? 1 : 0);
        for (let j = 0; j < d; j++) gW[j][c] += err * X[i][j];
        gb[c] += err;
      }
    }
    losses.push(loss / n);
    for (let j = 0; j < d; j++)
      for (let c = 0; c < numClasses; c++) W[j][c] -= eta * (gW[j][c] / n);
    for (let c = 0; c < numClasses; c++) b[c] -= eta * (gb[c] / n);
  }
  return { W, b, losses };
}

export function predictSoftmax(
  model: { W: number[][]; b: number[] },
  x: number[],
): number {
  let best = 0;
  let bestScore = -Infinity;
  for (let c = 0; c < model.b.length; c++) {
    let z = model.b[c];
    for (let j = 0; j < x.length; j++) z += x[j] * model.W[j][c];
    if (z > bestScore) {
      bestScore = z;
      best = c;
    }
  }
  return best;
}

/** Solve A*z = rhs by Gaussian elimination with partial pivoting. */
function solveLinearSystem(A: number[][], rhs: number[]): number[] {
  const n = rhs.length;
  const M = A.map((row, i) => [...row, rhs[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++)
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const div = M[col][col] || 1e-12;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col] / div;
      for (let c = col; c <= n; c++) M[r][c] -= factor * M[col][c];
    }
  }
  return M.map((row, i) => row[n] / (row[i] || 1e-12));
}

/** Ridge regression in closed form: minimize ||y - Xw - b||^2 + lambda*||w||^2. */
export function fitRidgeRegression(
  X: number[][],
  y: number[],
  lambda: number,
): { w: number[]; b: number } {
  const d = X[0]?.length ?? 0;
  const m = d + 1; // weights plus intercept (intercept unpenalized)
  const A = Array.from({ length: m }, () => new Array<number>(m).fill(0));
  const rhs = new Array<number>(m).fill(0);
  for (let i = 0; i < X.length; i++) {
    const row = [...X[i], 1];
    for (let r = 0; r < m; r++) {
      rhs[r] += row[r] * y[i];
      for (let c = 0; c < m; c++) A[r][c] += row[r] * row[c];
    }
  }
  for (let j = 0; j < d; j++) A[j][j] += lambda;
  const solution = solveLinearSystem(A, rhs);
  return { w: solution.slice(0, d), b: solution[d] };
}

export function predictRidge(model: { w: number[]; b: number }, x: number[]): number {
  return model.b + model.w.reduce((s, v, j) => s + v * x[j], 0);
}

export type TinyMlp = {
  W1: number[][]; // d x h
  b1: number[]; // h
  W2: number[]; // h
  b2: number;
};

function defaultTinyMlp(d = 2, h = 3): TinyMlp {
  const seed1 = [
    [0.5, -0.3, 0.8],
    [-0.6, 0.4, 0.2],
    [0.3, 0.7, -0.4],
    [-0.2, 0.1, 0.6],
  ];
  const W1 = Array.from({ length: d }, (_, j) =>
    Array.from({ length: h }, (_, k) => seed1[j % seed1.length][k % 3]),
  );
  return { W1, b1: [0, 0.1, -0.1].slice(0, h), W2: [0.7, -0.5, 0.3].slice(0, h), b2: 0 };
}

export function tinyMlpForward(model: TinyMlp, x: number[]): number {
  let z2 = model.b2;
  for (let k = 0; k < model.W2.length; k++) {
    let z1 = model.b1[k];
    for (let j = 0; j < x.length; j++) z1 += x[j] * model.W1[j][k];
    z2 += sigmoid(z1) * model.W2[k];
  }
  return sigmoid(z2);
}

/** Mean binary cross-entropy loss and exact backprop gradients for the tiny MLP. */
export function tinyMlpLossAndGradients(
  model: TinyMlp,
  X: number[][],
  y: number[],
): { loss: number; grads: TinyMlp } {
  const d = model.W1.length;
  const h = model.W2.length;
  const gW1 = Array.from({ length: d }, () => new Array<number>(h).fill(0));
  const gb1 = new Array<number>(h).fill(0);
  const gW2 = new Array<number>(h).fill(0);
  let gb2 = 0;
  let loss = 0;
  for (let i = 0; i < X.length; i++) {
    const a1: number[] = [];
    let z2 = model.b2;
    for (let k = 0; k < h; k++) {
      let z1 = model.b1[k];
      for (let j = 0; j < d; j++) z1 += X[i][j] * model.W1[j][k];
      a1.push(sigmoid(z1));
      z2 += a1[k] * model.W2[k];
    }
    const p = sigmoid(z2);
    const pc = Math.min(1 - 1e-15, Math.max(1e-15, p));
    loss += -(y[i] * Math.log(pc) + (1 - y[i]) * Math.log(1 - pc));
    const delta2 = p - y[i]; // d loss / d z2 for BCE + sigmoid
    for (let k = 0; k < h; k++) {
      gW2[k] += delta2 * a1[k];
      const delta1 = delta2 * model.W2[k] * a1[k] * (1 - a1[k]);
      for (let j = 0; j < d; j++) gW1[j][k] += delta1 * X[i][j];
      gb1[k] += delta1;
    }
    gb2 += delta2;
  }
  const n = X.length;
  for (let j = 0; j < d; j++)
    for (let k = 0; k < h; k++) gW1[j][k] /= n;
  return {
    loss: loss / n,
    grads: {
      W1: gW1,
      b1: gb1.map((v) => v / n),
      W2: gW2.map((v) => v / n),
      b2: gb2 / n,
    },
  };
}

/** Train the tiny MLP by full-batch gradient descent with backprop gradients. */
export function fitTinyMlp(
  X: number[][],
  y: number[],
  opts: { eta?: number; steps?: number; model?: TinyMlp } = {},
): { model: TinyMlp; losses: number[] } {
  const eta = opts.eta ?? 0.5;
  const steps = opts.steps ?? 600;
  const model = opts.model ?? defaultTinyMlp(X[0]?.length ?? 2, 3);
  const losses: number[] = [];
  for (let s = 0; s < steps; s++) {
    const { loss, grads } = tinyMlpLossAndGradients(model, X, y);
    losses.push(loss);
    for (let j = 0; j < model.W1.length; j++)
      for (let k = 0; k < model.W2.length; k++) model.W1[j][k] -= eta * grads.W1[j][k];
    for (let k = 0; k < model.W2.length; k++) {
      model.b1[k] -= eta * grads.b1[k];
      model.W2[k] -= eta * grads.W2[k];
    }
    model.b2 -= eta * grads.b2;
  }
  return { model, losses };
}

/** PageRank by power iteration; dangling nodes redistribute uniformly. */
export function pageRank(
  outNeighbors: number[][],
  opts: { damping?: number; iterations?: number } = {},
): number[] {
  const damping = opts.damping ?? 0.85;
  const iterations = opts.iterations ?? 200;
  const n = outNeighbors.length;
  if (n === 0) return [];
  let ranks = new Array<number>(n).fill(1 / n);
  for (let it = 0; it < iterations; it++) {
    const next = new Array<number>(n).fill((1 - damping) / n);
    let danglingMass = 0;
    for (let i = 0; i < n; i++) {
      const targets = outNeighbors[i] ?? [];
      if (targets.length === 0) {
        danglingMass += ranks[i];
        continue;
      }
      const share = (damping * ranks[i]) / targets.length;
      for (const t of targets) next[t] += share;
    }
    for (let i = 0; i < n; i++) next[i] += (damping * danglingMass) / n;
    const delta = next.reduce((s, v, i) => s + Math.abs(v - ranks[i]), 0);
    ranks = next;
    if (delta < 1e-12) break;
  }
  return ranks;
}

export type DecisionStump = {
  feature: number;
  threshold: number;
  polarity: 1 | -1; // predict 1 when polarity*(x - threshold) >= 0
};

export function stumpPredict(stump: DecisionStump, x: number[]): number {
  return stump.polarity * (x[stump.feature] - stump.threshold) >= 0 ? 1 : 0;
}

/** Weighted-error-minimizing decision stump over midpoint thresholds. */
export function fitDecisionStump(
  X: number[][],
  y: number[],
  weights: number[],
): { stump: DecisionStump; weightedError: number } {
  const d = X[0]?.length ?? 0;
  let best: { stump: DecisionStump; weightedError: number } | null = null;
  for (let f = 0; f < d; f++) {
    const values = [...new Set(X.map((row) => row[f]))].sort((a, b) => a - b);
    for (let v = 0; v + 1 < values.length; v++) {
      const threshold = (values[v] + values[v + 1]) / 2;
      for (const polarity of [1, -1] as const) {
        const stump: DecisionStump = { feature: f, threshold, polarity };
        let err = 0;
        for (let i = 0; i < X.length; i++)
          if (stumpPredict(stump, X[i]) !== y[i]) err += weights[i];
        if (!best || err < best.weightedError) best = { stump, weightedError: err };
      }
    }
  }
  return best ?? {
    stump: { feature: 0, threshold: 0, polarity: 1 },
    weightedError: 0.5,
  };
}

/** AdaBoost over decision stumps (labels 0/1; vote score >= 0 predicts 1). */
export function fitAdaBoost(
  X: number[][],
  y: number[],
  opts: { rounds?: number } = {},
): { rounds: { stump: DecisionStump; alpha: number }[] } {
  const rounds = opts.rounds ?? 10;
  const n = X.length;
  const weights = new Array<number>(n).fill(1 / n);
  const members: { stump: DecisionStump; alpha: number }[] = [];
  const sign = (v: number) => (v === 1 ? 1 : -1);
  for (let r = 0; r < rounds; r++) {
    const { stump, weightedError } = fitDecisionStump(X, y, weights);
    const err = Math.min(0.5 - 1e-12, Math.max(1e-12, weightedError));
    const alpha = 0.5 * Math.log((1 - err) / err);
    members.push({ stump, alpha });
    let total = 0;
    for (let i = 0; i < n; i++) {
      const pred = sign(stumpPredict(stump, X[i]));
      weights[i] *= Math.exp(-alpha * sign(y[i]) * pred);
      total += weights[i];
    }
    for (let i = 0; i < n; i++) weights[i] /= total;
    if (weightedError === 0) break;
  }
  return { rounds: members };
}

export function predictAdaBoost(
  model: { rounds: { stump: DecisionStump; alpha: number }[] },
  x: number[],
): number {
  let score = 0;
  for (const { stump, alpha } of model.rounds) {
    score += alpha * (stumpPredict(stump, x) === 1 ? 1 : -1);
  }
  return score >= 0 ? 1 : 0;
}
