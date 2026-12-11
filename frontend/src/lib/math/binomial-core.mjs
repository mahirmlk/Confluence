const MAX_TRIALS = 30;
const TRIALS_PER_THOUSAND = 1000;

/**
 * Exact binomial distribution for X ~ Binomial(n, p) via the stable
 * term-ratio recurrence pmf[j+1] = pmf[j] * (n-j)/(j+1) * p/(1-p).
 * No random sampling is performed anywhere in this module.
 */
export function inspectBinomial(n, p, k) {
  if (!Number.isInteger(n) || n < 1 || n > MAX_TRIALS) {
    throw new RangeError(`n must be an integer from 1 through ${MAX_TRIALS}.`);
  }
  if (typeof p !== "number" || !Number.isFinite(p)) {
    throw new TypeError("p must be a finite number.");
  }
  if (!(p > 0 && p < 1)) {
    throw new RangeError("p must be greater than 0 and less than 1.");
  }
  if (!Number.isInteger(k) || k < 0 || k > n) {
    throw new RangeError(`k must be an integer from 0 through n (${n}).`);
  }

  const pmf = new Array(n + 1);
  pmf[0] = (1 - p) ** n;
  const ratio = p / (1 - p);
  for (let j = 0; j < n; j += 1) {
    pmf[j + 1] = pmf[j] * ((n - j) / (j + 1)) * ratio;
  }

  let cdfThroughK = 0;
  for (let j = 0; j <= k; j += 1) cdfThroughK += pmf[j];
  let tailAtLeastK = 0;
  for (let j = k; j <= n; j += 1) tailAtLeastK += pmf[j];

  const mean = n * p;
  const variance = n * p * (1 - p);

  // Mode(s): floor((n+1)p), with a tie when (n+1)p is exactly an integer.
  const modeValue = (n + 1) * p;
  const modes = Number.isInteger(modeValue) && modeValue >= 1 && modeValue <= n
    ? [modeValue - 1, modeValue]
    : [Math.min(n, Math.max(0, Math.floor(modeValue)))];

  return {
    n,
    p,
    k,
    pmf,
    cdfThroughK,
    tailAtLeastK,
    probabilityExactlyK: pmf[k],
    expectedCountPerThousand: TRIALS_PER_THOUSAND * pmf[k],
    mean,
    variance,
    stdDev: Math.sqrt(variance),
    modes,
  };
}

export const BINOMIAL_LIMITS = Object.freeze({ maxTrials: MAX_TRIALS });
