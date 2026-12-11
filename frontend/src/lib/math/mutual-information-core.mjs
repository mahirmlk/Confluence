const SIZE = 3;
const MAX_WEIGHT = 10;
const LN2 = Math.log(2);

function validateJoint(value) {
  if (!Array.isArray(value) || value.length !== SIZE
    || value.some((row) => !Array.isArray(row) || row.length !== SIZE)) {
    throw new TypeError(`joint must contain exactly ${SIZE} rows of ${SIZE} weights.`);
  }
  let total = 0;
  for (const row of value) {
    for (const weight of row) {
      if (typeof weight !== "number" || !Number.isFinite(weight)) {
        throw new TypeError("joint weights must be finite numbers.");
      }
      if (weight < 0 || weight > MAX_WEIGHT) {
        throw new RangeError(`joint weights must be between 0 and ${MAX_WEIGHT}.`);
      }
      total += weight;
    }
  }
  if (total <= 0) {
    throw new RangeError("joint needs at least one positive weight to normalize.");
  }
  return total;
}

function entropy(probabilities) {
  return probabilities.reduce((sum, p) => (p > 0 ? sum - p * Math.log(p) : sum), 0);
}

/**
 * Mutual information for a joint distribution over X, Y in {0, 1, 2} given
 * as unnormalized weights. MI is computed directly as
 * sum_{x,y} P(x,y) log [P(x,y) / (P(x) P(y))] and cross-checked against
 * the decomposition H(X) + H(Y) - H(X, Y); the residual is reported.
 */
export function inspectMutualInformation(jointWeights) {
  const total = validateJoint(jointWeights);
  const joint = jointWeights.map((row) => row.map((weight) => weight / total));

  const marginalX = joint.map((row) => row.reduce((sum, value) => sum + value, 0));
  const marginalY = [0, 1, 2].map((column) => joint.reduce((sum, row) => sum + row[column], 0));

  const entropyX = entropy(marginalX);
  const entropyY = entropy(marginalY);
  const jointEntropy = entropy(joint.flat());

  let mutualInformation = 0;
  for (let i = 0; i < SIZE; i += 1) {
    for (let j = 0; j < SIZE; j += 1) {
      const pij = joint[i][j];
      if (pij > 0) mutualInformation += pij * Math.log(pij / (marginalX[i] * marginalY[j]));
    }
  }
  if (Math.abs(mutualInformation) < 1e-15) mutualInformation = 0;

  const decompositionMi = entropyX + entropyY - jointEntropy;
  const conditionalEntropyXGivenY = jointEntropy - entropyY;
  const conditionalEntropyYGivenX = jointEntropy - entropyX;

  const conditionalYGivenX = joint.map((row, i) => (
    marginalX[i] > 0 ? row.map((value) => value / marginalX[i]) : row.map(() => 0)
  ));

  const minEntropy = Math.min(entropyX, entropyY);

  return {
    jointWeights: jointWeights.map((row) => [...row]),
    joint,
    marginalX,
    marginalY,
    entropyX,
    entropyY,
    jointEntropy,
    mutualInformation,
    mutualInformationBits: mutualInformation / LN2,
    decompositionResidual: Math.abs(mutualInformation - decompositionMi),
    conditionalEntropyXGivenY,
    conditionalEntropyYGivenX,
    normalizedMutualInformation: minEntropy > 1e-15 ? mutualInformation / minEntropy : null,
    conditionalYGivenX,
  };
}

export const MUTUAL_INFORMATION_LIMITS = Object.freeze({
  size: SIZE,
  maxWeight: MAX_WEIGHT,
});
