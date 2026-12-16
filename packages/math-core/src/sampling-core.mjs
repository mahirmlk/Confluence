const REPLICATES = 200;
const MAX_SAMPLE_SIZE = 200;
const Z_95 = 1.96;
const SE_CURVE_POINTS = Object.freeze([2, 4, 8, 16, 32, 64, 128, 200]);

// Same seeded generator family as the diffusion lab (mulberry-style hash),
// duplicated here so the foundations kernel stays dependency-free.
function createRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4_294_967_296;
  };
}

function nextNormal(random) {
  const u1 = Math.max(random(), Number.EPSILON);
  const u2 = random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function validate(request) {
  if (!request || typeof request !== "object" || Array.isArray(request)) {
    throw new TypeError("Sampling request must be an object.");
  }
  const { mean, stdDev, sampleSize, seed } = request;
  if (typeof mean !== "number" || !Number.isFinite(mean)) throw new TypeError("mean must be a finite number.");
  if (Math.abs(mean) > 5) throw new RangeError("mean must be between -5 and 5.");
  if (typeof stdDev !== "number" || !Number.isFinite(stdDev)) throw new TypeError("stdDev must be a finite number.");
  if (!(stdDev >= 0.1 && stdDev <= 5)) throw new RangeError("stdDev must be between 0.1 and 5.");
  if (!Number.isInteger(sampleSize) || sampleSize < 2 || sampleSize > MAX_SAMPLE_SIZE) {
    throw new RangeError(`sampleSize must be an integer from 2 through ${MAX_SAMPLE_SIZE}.`);
  }
  if (!Number.isInteger(seed) || seed < 0 || seed > 9_999) {
    throw new RangeError("seed must be an integer from 0 through 9999.");
  }
  return { mean, stdDev, sampleSize, seed };
}

/**
 * Sampling distribution of the mean: simulate REPLICATES experiments of
 * size n from Normal(mean, stdDev) with a seeded generator, and compare
 * against theory (SE = sigma/sqrt(n), z-based 95% CI using known sigma).
 * The simulation is labeled as such; theoretical quantities are exact.
 */
export function inspectSampling(request) {
  const { mean, stdDev, sampleSize, seed } = validate(request);
  const random = createRandom(seed);

  const replicateMeans = [];
  for (let replicate = 0; replicate < REPLICATES; replicate += 1) {
    let total = 0;
    for (let draw = 0; draw < sampleSize; draw += 1) {
      total += mean + stdDev * nextNormal(random);
    }
    replicateMeans.push(total / sampleSize);
  }

  const theoreticalSe = stdDev / Math.sqrt(sampleSize);
  const ciHalfWidth = Z_95 * theoreticalSe;

  const empiricalMean = replicateMeans.reduce((sum, value) => sum + value, 0) / REPLICATES;
  const empiricalStd = Math.sqrt(
    replicateMeans.reduce((sum, value) => sum + (value - empiricalMean) ** 2, 0) / REPLICATES,
  );
  const coverage = replicateMeans.filter(
    (value) => value - ciHalfWidth <= mean && mean <= value + ciHalfWidth,
  ).length / REPLICATES;

  const minimum = Math.min(...replicateMeans);
  const maximum = Math.max(...replicateMeans);

  return {
    mean,
    stdDev,
    sampleSize,
    seed,
    replicates: REPLICATES,
    replicateMeans,
    theoreticalSe,
    ciHalfWidth,
    empiricalMean,
    empiricalStd,
    coverage,
    minimum,
    maximum,
    seCurve: SE_CURVE_POINTS.filter((n) => n <= MAX_SAMPLE_SIZE).map((n) => [n, stdDev / Math.sqrt(n)]),
  };
}

export const SAMPLING_LIMITS = Object.freeze({
  replicates: REPLICATES,
  maxSampleSize: MAX_SAMPLE_SIZE,
  z95: Z_95,
});
