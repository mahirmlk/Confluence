/**
 * Tiny analytic GAN: unimodal affine generator G(z) = a*z + b over
 * z ~ U[-1, 1] against a bimodal target (equal mixture of N(-2, 0.4^2)
 * and N(+2, 0.4^2)), logistic discriminator with a quadratic logit
 * D(x) = sigmoid(w*x + q*x^2 + c) (a linear logit cannot express
 * "both tails are real", which is itself part of the lesson).
 * Training alternates finite-difference gradient steps (1 discriminator
 * step, 1 generator step per iteration, non-saturating generator loss)
 * on seeded batches. Because the generator is unimodal and the target is
 * bimodal, mode collapse is the expected measured outcome: coverage of
 * the two modes is tracked explicitly instead of hidden by loss curves.
 * This is a 4-parameter teaching model, not an image GAN.
 */

const TARGET_MODES = [-2, 2];
const TARGET_SIGMA = 0.4;

function mulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let z = state;
    z = Math.imul(z ^ (z >>> 15), z | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng) {
  const u = Math.max(rng(), 1e-12);
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function sigmoid(value) {
  if (value >= 0) return 1 / (1 + Math.exp(-value));
  const e = Math.exp(value);
  return e / (1 + e);
}

function bce(probability, label) {
  const p = Math.min(1 - 1e-12, Math.max(1e-12, probability));
  return label === 1 ? -Math.log(p) : -Math.log(1 - p);
}

function sampleReal(rng, count) {
  return Array.from({ length: count }, () => {
    const mode = TARGET_MODES[rng() < 0.5 ? 0 : 1];
    return mode + TARGET_SIGMA * gaussian(rng);
  });
}

function sampleNoise(rng, count) {
  return Array.from({ length: count }, () => rng() * 2 - 1);
}

/** Fraction of samples within `radius` of either target mode (mode coverage). */
export function modeCoverage(samples, radius = 0.75) {
  if (!Array.isArray(samples) || samples.length === 0 || !samples.every(Number.isFinite)) {
    throw new RangeError("Mode coverage needs a non-empty finite sample array.");
  }
  const covered = samples.filter((x) => TARGET_MODES.some((mode) => Math.abs(x - mode) <= radius)).length;
  const left = samples.filter((x) => Math.abs(x - TARGET_MODES[0]) <= radius).length / samples.length;
  const right = samples.filter((x) => Math.abs(x - TARGET_MODES[1]) <= radius).length / samples.length;
  return { coverage: covered / samples.length, leftShare: left, rightShare: right };
}

/**
 * Run alternating finite-difference training.
 * Deterministic for a given seed: batches are regenerated per step from
 * mulberry32(seed + step) streams.
 */
export function trainTinyGan({ steps = 120, learningRate = 0.3, seed = 42, batchSize = 64 } = {}) {
  if (!Number.isInteger(steps) || steps < 1 || steps > 600) throw new RangeError("Steps must be an integer between 1 and 600.");
  if (!Number.isFinite(learningRate) || learningRate <= 0 || learningRate > 5) throw new RangeError("Learning rate must be between 0 (exclusive) and 5.");
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw new RangeError("Seed must be a 32-bit unsigned integer.");
  if (!Number.isInteger(batchSize) || batchSize < 8 || batchSize > 512) throw new RangeError("Batch size must be an integer between 8 and 512.");

  let generator = { a: 0.5, b: 0 };
  let discriminator = { w: 0.5, q: 0, c: 0 };
  const history = [];
  const dProb = (params, x) => sigmoid(params.w * x + params.q * x * x + params.c);

  const discriminatorLoss = (params, real, noise) => {
    let loss = 0;
    for (const x of real) loss += bce(dProb(params, x), 1);
    for (const z of noise) loss += bce(dProb(params, generator.a * z + generator.b), 0);
    return loss / (real.length + noise.length);
  };
  const generatorLoss = (params, noise) => {
    let loss = 0;
    for (const z of noise) loss += bce(dProb(discriminator, params.a * z + params.b), 1);
    return loss / noise.length;
  };
  const fdGradient = (lossAt, params, keys) => {
    const eps = 1e-5;
    return keys.map((key) => {
      const plus = { ...params, [key]: params[key] + eps };
      const minus = { ...params, [key]: params[key] - eps };
      return (lossAt(plus) - lossAt(minus)) / (2 * eps);
    });
  };

  for (let step = 0; step <= steps; step += 1) {
    const rng = mulberry32((seed + step * 7919) >>> 0);
    const real = sampleReal(rng, batchSize);
    const noise = sampleNoise(rng, batchSize);
    const generated = noise.map((z) => generator.a * z + generator.b);
    const coverage = modeCoverage(generated);
    let dAccuracy = 0;
    for (const x of real) dAccuracy += (dProb(discriminator, x) >= 0.5 ? 1 : 0);
    for (const x of generated) dAccuracy += (dProb(discriminator, x) < 0.5 ? 1 : 0);
    history.push({
      step,
      discriminatorLoss: discriminatorLoss(discriminator, real, noise),
      generatorLoss: generatorLoss(generator, noise),
      discriminatorAccuracy: dAccuracy / (real.length + generated.length),
      coverage: coverage.coverage,
      leftShare: coverage.leftShare,
      rightShare: coverage.rightShare,
      generatorA: generator.a,
      generatorB: generator.b,
    });
    if (step === steps) break;

    const dGrad = fdGradient((p) => discriminatorLoss(p, real, noise), discriminator, ["w", "q", "c"]);
    discriminator = {
      w: discriminator.w - learningRate * dGrad[0],
      q: discriminator.q - learningRate * dGrad[1],
      c: discriminator.c - learningRate * dGrad[2],
    };
    const gGrad = fdGradient((p) => generatorLoss(p, noise), generator, ["a", "b"]);
    generator = { a: generator.a - learningRate * gGrad[0], b: generator.b - learningRate * gGrad[1] };
  }
  const finalRng = mulberry32((seed + steps * 7919) >>> 0);
  const finalReal = sampleReal(finalRng, batchSize);
  const finalNoise = sampleNoise(finalRng, batchSize);
  const finalSamples = finalNoise.map((z) => generator.a * z + generator.b);
  return { history, generator, discriminator, targetModes: [...TARGET_MODES], finalSamples, finalReal };
}

export const GAN_TARGET = Object.freeze({ modes: [...TARGET_MODES], sigma: TARGET_SIGMA });
