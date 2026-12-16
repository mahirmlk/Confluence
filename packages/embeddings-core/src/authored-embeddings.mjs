/**
 * Authored teaching embeddings for the LLM-01 embedding explorer.
 *
 * Each vocabulary vector is hand-authored over interpretable semantic
 * features (living, mammal, bird, aquatic, flies, big, wheeled, edible,
 * sweet, dangerous). These are NOT pretrained model embeddings and carry
 * no corpus statistics: nearest neighbors are meaningful exactly because
 * the features transparently encode semantics, which the explorer states
 * openly. Search is exact brute force over all vectors; the 2D view is a
 * PCA projection whose distance distortion is measured and reported.
 */

export const EMBEDDING_FEATURES = Object.freeze([
  "living", "mammal", "bird", "aquatic", "flies", "big", "wheeled", "edible", "sweet", "dangerous",
]);

export const EMBEDDING_MODEL_CARD = Object.freeze({
  name: "authored-teaching-embeddings-v1",
  kind: "hand-authored semantic feature vectors (not a pretrained model)",
  dimensions: EMBEDDING_FEATURES.length,
  vocabularySize: 22,
});

const V = (living, mammal, bird, aquatic, flies, big, wheeled, edible, sweet, dangerous) => [
  living, mammal, bird, aquatic, flies, big, wheeled, edible, sweet, dangerous,
];

export const AUTHORED_VOCABULARY = Object.freeze([
  { word: "dog", vector: V(1, 1, 0, 0, 0, 0.4, 0, 0, 0, 0.1) },
  { word: "cat", vector: V(1, 1, 0, 0, 0, 0.2, 0, 0, 0.1, 0) },
  { word: "wolf", vector: V(1, 1, 0, 0, 0, 0.6, 0, 0, 0, 0.5) },
  { word: "fox", vector: V(1, 1, 0, 0, 0, 0.3, 0, 0, 0, 0.2) },
  { word: "eagle", vector: V(1, 0, 1, 0, 1, 0.3, 0, 0, 0, 0.5) },
  { word: "penguin", vector: V(1, 0, 1, 1, 0, 0.3, 0, 0, 0, 0) },
  { word: "salmon", vector: V(1, 0, 0, 1, 0, 0.3, 0, 1, 0, 0) },
  { word: "shark", vector: V(1, 0, 0, 1, 0, 0.8, 0, 0, 0, 0.8) },
  { word: "oak", vector: V(1, 0, 0, 0, 0, 0.8, 0, 0, 0, 0) },
  { word: "flower", vector: V(1, 0, 0, 0, 0, 0.1, 0, 0, 0.3, 0) },
  { word: "car", vector: V(0, 0, 0, 0, 0, 0.7, 1, 0, 0, 0.1) },
  { word: "bus", vector: V(0, 0, 0, 0, 0, 0.9, 1, 0, 0, 0.1) },
  { word: "bicycle", vector: V(0, 0, 0, 0, 0, 0.2, 1, 0, 0, 0) },
  { word: "train", vector: V(0, 0, 0, 0, 0, 0.9, 1, 0, 0, 0.2) },
  { word: "airplane", vector: V(0, 0, 0, 0, 1, 0.9, 0, 0, 0, 0.2) },
  { word: "boat", vector: V(0, 0, 0, 1, 0, 0.8, 0, 0, 0, 0.1) },
  { word: "apple", vector: V(0, 0, 0, 0, 0, 0.15, 0, 1, 1, 0) },
  { word: "banana", vector: V(0, 0, 0, 0, 0, 0.2, 0, 1, 1, 0) },
  { word: "bread", vector: V(0, 0, 0, 0, 0, 0.25, 0, 1, 0.1, 0) },
  { word: "cheese", vector: V(0, 0, 0, 0, 0, 0.25, 0, 1, 0.2, 0) },
  { word: "honey", vector: V(0, 0, 0, 0, 0, 0.1, 0, 1, 1, 0) },
  { word: "pizza", vector: V(0, 0, 0, 0, 0, 0.3, 0, 1, 0.2, 0) },
]);

const METRICS = ["cosine", "dot", "euclidean"];

function assertVector(vector, name = "Vector") {
  if (!Array.isArray(vector) || vector.length !== EMBEDDING_FEATURES.length || !vector.every(Number.isFinite)) {
    throw new RangeError(`${name} must be ${EMBEDDING_FEATURES.length} finite numbers.`);
  }
}

export function vectorNorm(vector) {
  assertVector(vector);
  return Math.sqrt(vector.reduce((sum, v) => sum + v * v, 0));
}

export function cosineSimilarity(left, right) {
  assertVector(left, "Left vector");
  assertVector(right, "Right vector");
  const denom = vectorNorm(left) * vectorNorm(right);
  if (denom === 0) return 0;
  return left.reduce((sum, v, i) => sum + v * right[i], 0) / denom;
}

export function dotProduct(left, right) {
  assertVector(left, "Left vector");
  assertVector(right, "Right vector");
  return left.reduce((sum, v, i) => sum + v * right[i], 0);
}

export function euclideanDistance(left, right) {
  assertVector(left, "Left vector");
  assertVector(right, "Right vector");
  return Math.sqrt(left.reduce((sum, v, i) => sum + (v - right[i]) ** 2, 0));
}

/**
 * Exact nearest neighbors of `word` over the authored vocabulary.
 * `score` follows the metric semantics: cosine/dot are similarities
 * (higher first), euclidean is a distance (lower first). Cosine is
 * always reported alongside for cross-metric comparison.
 */
export function nearestNeighbors(word, metric = "cosine", k = 5) {
  if (!METRICS.includes(metric)) {
    throw new RangeError(`Unknown metric "${String(metric)}". Expected one of: ${METRICS.join(", ")}.`);
  }
  if (!Number.isInteger(k) || k < 1 || k > AUTHORED_VOCABULARY.length - 1) {
    throw new RangeError(`k must be an integer between 1 and ${AUTHORED_VOCABULARY.length - 1}.`);
  }
  const query = AUTHORED_VOCABULARY.find((entry) => entry.word === word);
  if (!query) throw new RangeError(`Unknown word "${String(word)}". Choose from the authored vocabulary.`);
  const rows = AUTHORED_VOCABULARY
    .filter((entry) => entry.word !== word)
    .map((entry) => ({
      word: entry.word,
      score: metric === "cosine"
        ? cosineSimilarity(query.vector, entry.vector)
        : metric === "dot"
          ? dotProduct(query.vector, entry.vector)
          : euclideanDistance(query.vector, entry.vector),
      cosine: cosineSimilarity(query.vector, entry.vector),
      euclidean: euclideanDistance(query.vector, entry.vector),
      norm: vectorNorm(entry.vector),
    }));
  rows.sort((a, b) => (metric === "euclidean" ? a.score - b.score : b.score - a.score));
  return { query: word, metric, queryNorm: vectorNorm(query.vector), neighbors: rows.slice(0, k) };
}

function powerIteration(matrix, seedVector) {
  let vector = [...seedVector];
  for (let iteration = 0; iteration < 200; iteration += 1) {
    const next = matrix.map((row) => row.reduce((sum, v, j) => sum + v * vector[j], 0));
    const norm = Math.sqrt(next.reduce((sum, v) => sum + v * v, 0));
    if (norm === 0) return { vector: next, eigenvalue: 0 };
    vector = next.map((v) => v / norm);
  }
  const value = vector.reduce((sum, v, i) => sum + v * matrix[i].reduce((acc, x, j) => acc + x * vector[j], 0), 0);
  return { vector, eigenvalue: value };
}

/** Pearson correlation between two equal-length finite arrays (projection distortion). */
export function pearsonCorrelation(left, right) {
  if (!Array.isArray(left) || !Array.isArray(right) || left.length === 0 || left.length !== right.length
    || !left.every(Number.isFinite) || !right.every(Number.isFinite)) {
    throw new RangeError("Correlation needs two matching non-empty finite arrays.");
  }
  const mean = (xs) => xs.reduce((s, v) => s + v, 0) / xs.length;
  const ml = mean(left);
  const mr = mean(right);
  let numerator = 0;
  let denomL = 0;
  let denomR = 0;
  left.forEach((v, i) => {
    numerator += (v - ml) * (right[i] - mr);
    denomL += (v - ml) ** 2;
    denomR += (right[i] - mr) ** 2;
  });
  const denom = Math.sqrt(denomL * denomR);
  return denom === 0 ? 0 : numerator / denom;
}

/**
 * Exact 2D PCA projection (covariance power iteration with deflation,
 * deterministic seeds) plus measured distance distortion: Pearson
 * correlation between original-space and projected pairwise distances.
 */
export function projectVocabulary2d() {
  const dimension = EMBEDDING_FEATURES.length;
  const rows = AUTHORED_VOCABULARY.map((entry) => entry.vector);
  const means = Array.from({ length: dimension }, (_, j) =>
    rows.reduce((sum, row) => sum + row[j], 0) / rows.length);
  const centered = rows.map((row) => row.map((v, j) => v - means[j]));
  const covariance = Array.from({ length: dimension }, (_, i) =>
    Array.from({ length: dimension }, (_, j) =>
      centered.reduce((sum, row) => sum + row[i] * row[j], 0) / rows.length));

  const first = powerIteration(covariance, Array.from({ length: dimension }, (_, i) => 1 + (i % 3) * 0.1));
  const deflated = covariance.map((row, i) => row.map((v, j) => v - first.eigenvalue * first.vector[i] * first.vector[j]));
  const second = powerIteration(deflated, Array.from({ length: dimension }, (_, i) => (i % 2 === 0 ? 1 : -0.5)));
  const totalVariance = covariance.reduce((sum, row, i) => sum + row[i], 0);

  const projections = AUTHORED_VOCABULARY.map((entry, index) => ({
    word: entry.word,
    x: centered[index].reduce((sum, v, j) => sum + v * first.vector[j], 0),
    y: centered[index].reduce((sum, v, j) => sum + v * second.vector[j], 0),
  }));

  const originalDistances = [];
  const projectedDistances = [];
  for (let i = 0; i < AUTHORED_VOCABULARY.length; i += 1) {
    for (let j = i + 1; j < AUTHORED_VOCABULARY.length; j += 1) {
      originalDistances.push(euclideanDistance(rows[i], rows[j]));
      projectedDistances.push(Math.hypot(
        projections[i].x - projections[j].x,
        projections[i].y - projections[j].y,
      ));
    }
  }
  return {
    projections,
    explainedVarianceRatio: [
      totalVariance > 0 ? first.eigenvalue / totalVariance : 0,
      totalVariance > 0 ? second.eigenvalue / totalVariance : 0,
    ],
    distanceCorrelation: pearsonCorrelation(originalDistances, projectedDistances),
    dimensions: [...EMBEDDING_FEATURES],
  };
}
