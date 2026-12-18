const MAX_MEAN_ABS = 5;
const MIN_STD_DEV = 0.1;
const MAX_STD_DEV = 5;
const MIN_RATE = 0.05;
const MAX_RATE = 5;
const CURVE_POINTS = 61;

// Abramowitz & Stegun 7.1.26 erf approximation (|epsilon| <= 1.5e-7).
function erf(x) {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return sign * y;
}

export function normalCdf(z) {
  return 0.5 * (1 + erf(z / Math.SQRT2));
}

export function normalPpf(p) {
  if (typeof p !== "number" || !Number.isFinite(p)) throw new TypeError("p must be a finite number.");
  if (!(p > 0 && p < 1)) throw new RangeError("p must be greater than 0 and less than 1.");
  let lo = -12;
  let hi = 12;
  for (let iteration = 0; iteration < 200; iteration += 1) {
    const mid = (lo + hi) / 2;
    if (normalCdf(mid) < p) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

function finiteNumber(value, name) {
  if (typeof value !== "number" || !Number.isFinite(value)) throw new TypeError(`${name} must be a finite number.`);
  return value;
}

function sampleCurve(xs, pdf) {
  return xs.map((x) => pdf(x));
}

function inspectNormal(mean, stdDev, a, b) {
  const pdf = (x) => Math.exp(-((x - mean) ** 2) / (2 * stdDev ** 2)) / (stdDev * Math.sqrt(2 * Math.PI));
  const cdf = (x) => normalCdf((x - mean) / stdDev);
  const lo = Math.min(a, mean - 4 * stdDev);
  const hi = Math.max(b, mean + 4 * stdDev);
  const curveX = Array.from({ length: CURVE_POINTS }, (_, i) => lo + ((hi - lo) * i) / (CURVE_POINTS - 1));
  const probabilityBelowA = cdf(a);
  const probabilityAboveB = 1 - cdf(b);
  return {
    distribution: "normal",
    parameters: { mean, stdDev },
    a,
    b,
    probabilityBetween: Math.max(0, cdf(b) - cdf(a)),
    probabilityBelowA,
    probabilityAboveB,
    densityAtA: pdf(a),
    densityAtB: pdf(b),
    mean,
    variance: stdDev ** 2,
    stdDev,
    median: mean,
    q025: mean + stdDev * normalPpf(0.025),
    q975: mean + stdDev * normalPpf(0.975),
    modes: [mean],
    curveX,
    curvePdf: sampleCurve(curveX, pdf),
  };
}

function inspectExponential(rate, a, b) {
  const pdf = (x) => (x < 0 ? 0 : rate * Math.exp(-rate * x));
  const cdf = (x) => (x < 0 ? 0 : 1 - Math.exp(-rate * x));
  const hi = Math.max(b, 4 / rate);
  const curveX = Array.from({ length: CURVE_POINTS }, (_, i) => (hi * i) / (CURVE_POINTS - 1));
  const mean = 1 / rate;
  const quantile = (p) => -Math.log(1 - p) / rate;
  return {
    distribution: "exponential",
    parameters: { rate },
    a,
    b,
    probabilityBetween: Math.max(0, cdf(b) - cdf(a)),
    probabilityBelowA: cdf(a),
    probabilityAboveB: 1 - cdf(b),
    densityAtA: pdf(a),
    densityAtB: pdf(b),
    mean,
    variance: mean ** 2,
    stdDev: mean,
    median: quantile(0.5),
    q025: quantile(0.025),
    q975: quantile(0.975),
    modes: [0],
    curveX,
    curvePdf: sampleCurve(curveX, pdf),
  };
}

/**
 * Exact continuous distributions for the statistics lesson. Normal uses the
 * erf-based CDF (A&S 7.1.26, |error| <= 1.5e-7) and bisection quantiles;
 * exponential uses closed forms. No random sampling is performed.
 */
export function inspectContinuous(request) {
  if (!request || typeof request !== "object" || Array.isArray(request)) {
    throw new TypeError("Continuous distribution request must be an object.");
  }
  const { distribution, a, b } = request;
  const lower = finiteNumber(a, "a");
  const upper = finiteNumber(b, "b");
  if (lower > upper) throw new RangeError("a must be less than or equal to b.");
  if (distribution === "normal") {
    const mean = finiteNumber(request.mean, "mean");
    const stdDev = finiteNumber(request.stdDev, "stdDev");
    if (Math.abs(mean) > MAX_MEAN_ABS) throw new RangeError(`mean must be between -${MAX_MEAN_ABS} and ${MAX_MEAN_ABS}.`);
    if (!(stdDev >= MIN_STD_DEV && stdDev <= MAX_STD_DEV)) throw new RangeError(`stdDev must be between ${MIN_STD_DEV} and ${MAX_STD_DEV}.`);
    if (Math.abs(lower) > 30 || Math.abs(upper) > 30) throw new RangeError("a and b must be between -30 and 30.");
    return inspectNormal(mean, stdDev, lower, upper);
  }
  if (distribution === "exponential") {
    const rate = finiteNumber(request.rate, "rate");
    if (!(rate >= MIN_RATE && rate <= MAX_RATE)) throw new RangeError(`rate must be between ${MIN_RATE} and ${MAX_RATE}.`);
    if (lower < 0 || Math.abs(upper) > 30) throw new RangeError("a must be at least 0 and b at most 30.");
    return inspectExponential(rate, lower, upper);
  }
  throw new RangeError("distribution must be \"normal\" or \"exponential\".");
}

export const CONTINUOUS_LIMITS = Object.freeze({
  maxMeanAbs: MAX_MEAN_ABS,
  minStdDev: MIN_STD_DEV,
  maxStdDev: MAX_STD_DEV,
  minRate: MIN_RATE,
  maxRate: MAX_RATE,
  curvePoints: CURVE_POINTS,
});
