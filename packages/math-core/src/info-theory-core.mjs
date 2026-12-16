const OUTCOMES = 4;
const MAX_WEIGHT = 10;
const LN2 = Math.log(2);

function validateWeights(name, value) {
  if (!Array.isArray(value) || value.length !== OUTCOMES) {
    throw new TypeError(`${name} must contain exactly ${OUTCOMES} weights.`);
  }
  let total = 0;
  for (const weight of value) {
    if (typeof weight !== "number" || !Number.isFinite(weight)) {
      throw new TypeError(`${name} weights must be finite numbers.`);
    }
    if (weight < 0 || weight > MAX_WEIGHT) {
      throw new RangeError(`${name} weights must be between 0 and ${MAX_WEIGHT}.`);
    }
    total += weight;
  }
  if (total <= 0) {
    throw new RangeError(`${name} needs at least one positive weight to normalize.`);
  }
  return total;
}

function normalize(weights, total) {
  return weights.map((weight) => weight / total);
}

function entropyNats(probabilities) {
  return probabilities.reduce((sum, p) => (p > 0 ? sum - p * Math.log(p) : sum), 0);
}

/** Cross-entropy H(p, q); null (infinite) when q gives zero mass where p is positive. */
function crossEntropy(p, q) {
  let total = 0;
  for (let i = 0; i < p.length; i += 1) {
    if (p[i] > 0 && q[i] === 0) return null;
    if (p[i] > 0) total -= p[i] * Math.log(q[i]);
  }
  return total;
}

/** KL divergence D(p||q) in nats; null (infinite) on support mismatch. */
function klDivergence(p, q) {
  let total = 0;
  for (let i = 0; i < p.length; i += 1) {
    if (p[i] > 0 && q[i] === 0) return null;
    if (p[i] > 0) total += p[i] * Math.log(p[i] / q[i]);
  }
  // Guard against tiny negative values from floating-point cancellation.
  return Math.abs(total) < 1e-15 ? 0 : total;
}

export function inspectInfoTheory(pWeights, qWeights) {
  const pTotal = validateWeights("p", pWeights);
  const qTotal = validateWeights("q", qWeights);
  const p = normalize(pWeights, pTotal);
  const q = normalize(qWeights, qTotal);

  const entropyP = entropyNats(p);
  const entropyQ = entropyNats(q);
  const crossEntropyPQ = crossEntropy(p, q);
  const crossEntropyQP = crossEntropy(q, p);
  const klPQ = klDivergence(p, q);
  const klQP = klDivergence(q, p);

  const mixture = p.map((value, index) => (value + q[index]) / 2);
  const jsDivergence = (klDivergence(p, mixture) ?? 0) / 2 + (klDivergence(q, mixture) ?? 0) / 2;

  return {
    pWeights: [...pWeights],
    qWeights: [...qWeights],
    p,
    q,
    entropyP,
    entropyQ,
    entropyPBits: entropyP / LN2,
    entropyQBits: entropyQ / LN2,
    crossEntropyPQ,
    crossEntropyQP,
    klPQ,
    klQP,
    jsDivergence,
    maxEntropy: Math.log(OUTCOMES),
  };
}

export const INFO_THEORY_LIMITS = Object.freeze({
  outcomes: OUTCOMES,
  maxWeight: MAX_WEIGHT,
});
