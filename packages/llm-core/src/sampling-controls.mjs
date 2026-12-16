const MAX_VOCAB_SIZE = 65_536;
const MAX_HISTORY_SIZE = 8_192;

function assertLogits(logits) {
  if (!Array.isArray(logits) || logits.length === 0 || logits.length > MAX_VOCAB_SIZE) {
    throw new RangeError(`logits must contain 1 to ${MAX_VOCAB_SIZE} vocabulary scores`);
  }
  if (!logits.every(Number.isFinite)) {
    throw new TypeError("logits must contain only finite numbers");
  }
}

function softmax(scores) {
  const maximum = Math.max(...scores);
  const exponentials = scores.map((score) => Math.exp(score - maximum));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  if (!Number.isFinite(total) || total <= 0) throw new RangeError("scores could not be normalized");
  return exponentials.map((value) => value / total);
}

function validateHistory(previousTokenIds, vocabularySize) {
  if (!Array.isArray(previousTokenIds) || previousTokenIds.length > MAX_HISTORY_SIZE) {
    throw new RangeError(`previousTokenIds must contain at most ${MAX_HISTORY_SIZE} token IDs`);
  }
  for (const tokenId of previousTokenIds) {
    if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= vocabularySize) {
      throw new RangeError("previousTokenIds must contain valid vocabulary indices");
    }
  }
}

/**
 * Apply temperature and optional top-k/top-p filtering to actual next-token logits.
 * Ties are resolved by lower token ID. top-p is evaluated on the normalized
 * distribution left after top-k, includes the threshold-crossing token, and
 * the returned probabilities are renormalized over the surviving candidates.
 */
export function prepareSamplingDistribution({
  logits,
  previousTokenIds = [],
  repetitionPenalty = 1,
  temperature = 1,
  topK = null,
  topP = 1,
}) {
  assertLogits(logits);
  validateHistory(previousTokenIds, logits.length);
  if (!Number.isFinite(repetitionPenalty) || repetitionPenalty < 1 || repetitionPenalty > 10) {
    throw new RangeError("repetitionPenalty must be between 1 and 10");
  }
  if (!Number.isFinite(temperature) || temperature <= 0 || temperature > 10) {
    throw new RangeError("temperature must be greater than 0 and at most 10");
  }
  if (topK !== null && (!Number.isInteger(topK) || topK < 1 || topK > logits.length)) {
    throw new RangeError("topK must be null or an integer within the vocabulary size");
  }
  if (!Number.isFinite(topP) || topP <= 0 || topP > 1) {
    throw new RangeError("topP must be greater than 0 and at most 1");
  }

  const adjusted = logits.slice();
  if (repetitionPenalty > 1) {
    for (const tokenId of new Set(previousTokenIds)) {
      adjusted[tokenId] = adjusted[tokenId] < 0
        ? adjusted[tokenId] * repetitionPenalty
        : adjusted[tokenId] / repetitionPenalty;
    }
  }
  const scaled = adjusted.map((score) => score / temperature);
  const allProbabilities = softmax(scaled);
  const ordered = scaled
    .map((score, tokenId) => ({ tokenId, score }))
    .sort((a, b) => b.score - a.score || a.tokenId - b.tokenId);
  const topKCandidates = topK === null ? ordered : ordered.slice(0, topK);
  const afterTopK = softmax(topKCandidates.map(({ score }) => score));

  let keptCount = topKCandidates.length;
  if (topP < 1) {
    let cumulative = 0;
    keptCount = 0;
    for (const probability of afterTopK) {
      keptCount += 1;
      cumulative += probability;
      if (cumulative >= topP) break;
    }
  }

  const survivors = topKCandidates.slice(0, keptCount);
  const finalProbabilities = softmax(survivors.map(({ score }) => score));
  const candidateProbabilities = new Map(
    topKCandidates.map(({ tokenId }, index) => [tokenId, afterTopK[index]]),
  );
  const finalByToken = new Map(
    survivors.map(({ tokenId }, index) => [tokenId, finalProbabilities[index]]),
  );

  return {
    adjustedLogits: adjusted,
    temperatureScaledLogits: scaled,
    distributionBeforeFiltering: allProbabilities,
    candidates: topKCandidates.map(({ tokenId }) => ({
      tokenId,
      probabilityAfterTopK: candidateProbabilities.get(tokenId),
      probabilityAfterFiltering: finalByToken.get(tokenId) ?? 0,
      retained: finalByToken.has(tokenId),
    })),
    retainedTokenIds: survivors.map(({ tokenId }) => tokenId),
    probabilities: finalProbabilities,
    removedCount: logits.length - survivors.length,
  };
}

/** Select one token from a computed distribution using an explicit U[0,1) draw. */
export function sampleFromDistribution(tokenIds, probabilities, randomValue) {
  if (!Array.isArray(tokenIds) || !Array.isArray(probabilities)
    || tokenIds.length === 0 || tokenIds.length !== probabilities.length) {
    throw new TypeError("tokenIds and probabilities must be non-empty arrays of equal length");
  }
  if (!Number.isFinite(randomValue) || randomValue < 0 || randomValue >= 1) {
    throw new RangeError("randomValue must be in the half-open interval [0, 1)");
  }
  if (tokenIds.some((tokenId) => !Number.isInteger(tokenId) || tokenId < 0)
    || new Set(tokenIds).size !== tokenIds.length) {
    throw new RangeError("tokenIds must be unique non-negative integers");
  }
  if (probabilities.some((probability) => !Number.isFinite(probability) || probability < 0)) {
    throw new RangeError("probabilities must be finite non-negative values");
  }
  const total = probabilities.reduce((sum, value) => sum + value, 0);
  if (Math.abs(total - 1) > 1e-9) throw new RangeError("probabilities must sum to 1");

  let cumulative = 0;
  for (let index = 0; index < tokenIds.length; index += 1) {
    cumulative += probabilities[index];
    if (randomValue < cumulative || index === tokenIds.length - 1) {
      return {
        tokenId: tokenIds[index],
        probability: probabilities[index],
        cumulativeProbability: cumulative,
      };
    }
  }
  throw new Error("unreachable sampling state");
}

export const SAMPLING_LIMITS = Object.freeze({
  maxVocabularySize: MAX_VOCAB_SIZE,
  maxHistorySize: MAX_HISTORY_SIZE,
  maxTemperature: 10,
  maxRepetitionPenalty: 10,
});
