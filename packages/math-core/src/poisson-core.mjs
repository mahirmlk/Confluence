const MAX_LAMBDA = 20;
const MAX_SUPPORT = 80;
const INTERVALS_PER_THOUSAND = 1000;

/**
 * Exact Poisson distribution for X ~ Poisson(lambda) via the stable
 * term-ratio recurrence pmf[j+1] = pmf[j] * lambda / (j+1), starting from
 * pmf[0] = e^-lambda. Support extends until terms fall below 1e-15 (and
 * always covers k), capped at MAX_SUPPORT. No random sampling anywhere.
 */
export function inspectPoisson(lambda, k) {
  if (typeof lambda !== "number" || !Number.isFinite(lambda)) {
    throw new TypeError("lambda must be a finite number.");
  }
  if (!(lambda > 0 && lambda <= MAX_LAMBDA)) {
    throw new RangeError(`lambda must be greater than 0 and at most ${MAX_LAMBDA}.`);
  }
  if (!Number.isInteger(k) || k < 0 || k > MAX_SUPPORT) {
    throw new RangeError(`k must be an integer from 0 through ${MAX_SUPPORT}.`);
  }

  const pmf = [Math.exp(-lambda)];
  while (pmf.length <= MAX_SUPPORT) {
    const j = pmf.length - 1;
    if (j >= k && pmf[j] < 1e-15) break;
    pmf.push(pmf[j] * (lambda / (j + 1)));
  }

  let cdfThroughK = 0;
  for (let j = 0; j <= k; j += 1) cdfThroughK += pmf[j] ?? 0;
  let belowK = 0;
  for (let j = 0; j < k; j += 1) belowK += pmf[j] ?? 0;
  const tailAtLeastK = Math.max(0, 1 - belowK);

  const mean = lambda;
  const variance = lambda;

  // Mode(s): floor(lambda), with a tie at lambda-1 and lambda when lambda
  // is a positive integer (PMF rises while lambda/(j+1) > 1).
  const modes = Number.isInteger(lambda) && lambda >= 1
    ? [lambda - 1, lambda]
    : [Math.floor(lambda)];

  return {
    lambda,
    k,
    pmf,
    cdfThroughK,
    tailAtLeastK,
    probabilityExactlyK: pmf[k] ?? 0,
    expectedCountPerThousand: INTERVALS_PER_THOUSAND * (pmf[k] ?? 0),
    mean,
    variance,
    stdDev: Math.sqrt(variance),
    modes,
  };
}

export const POISSON_LIMITS = Object.freeze({ maxLambda: MAX_LAMBDA, maxSupport: MAX_SUPPORT });
