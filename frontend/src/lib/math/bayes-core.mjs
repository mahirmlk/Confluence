const POPULATION = 10_000;

function validateProbability(name, value, { allowZero = false, allowOne = false } = {}) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number.`);
  }
  const aboveLower = allowZero ? value >= 0 : value > 0;
  const belowUpper = allowOne ? value <= 1 : value < 1;
  if (!aboveLower || !belowUpper) {
    throw new RangeError(
      `${name} must be ${allowZero ? "at least 0" : "greater than 0"} and ${allowOne ? "at most 1" : "less than 1"}.`,
    );
  }
}

/**
 * Bayes' rule for a binary test. prevalence = P(D), sensitivity = P(+|D),
 * specificity = P(-|not D). All outputs are exact posterior probabilities
 * from the formulas; the per-10,000 table is expected counts (not sampled),
 * so fractional people are a deliberate, labeled modelling choice.
 */
export function inspectBayes(prevalence, sensitivity, specificity) {
  validateProbability("prevalence", prevalence);
  validateProbability("sensitivity", sensitivity, { allowZero: true, allowOne: true });
  validateProbability("specificity", specificity, { allowZero: true, allowOne: true });

  const falsePositiveRate = 1 - specificity;
  const falseNegativeRate = 1 - sensitivity;

  const pPositive = sensitivity * prevalence + falsePositiveRate * (1 - prevalence);
  const pNegative = 1 - pPositive;
  const ppv = pPositive > 0 ? (sensitivity * prevalence) / pPositive : null;
  const npv = pNegative > 0
    ? (specificity * (1 - prevalence)) / pNegative
    : null;

  const priorOdds = prevalence / (1 - prevalence);
  const likelihoodRatioPositive = falsePositiveRate > 0 ? sensitivity / falsePositiveRate : null;
  const likelihoodRatioNegative = specificity > 0 ? falseNegativeRate / specificity : null;
  const posteriorOddsPositive = likelihoodRatioPositive === null
    ? null
    : priorOdds * likelihoodRatioPositive;

  return {
    prevalence,
    sensitivity,
    specificity,
    pPositive,
    pNegative,
    ppv,
    npv,
    priorOdds,
    likelihoodRatioPositive,
    likelihoodRatioNegative,
    posteriorOddsPositive,
    frequencyTable: {
      population: POPULATION,
      truePositives: POPULATION * sensitivity * prevalence,
      falsePositives: POPULATION * falsePositiveRate * (1 - prevalence),
      falseNegatives: POPULATION * falseNegativeRate * prevalence,
      trueNegatives: POPULATION * specificity * (1 - prevalence),
    },
  };
}

export const BAYES_LIMITS = Object.freeze({ population: POPULATION });
