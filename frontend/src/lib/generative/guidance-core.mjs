/**
 * Classifier-free guidance on an analytic two-class Gaussian mixture.
 *
 * Class A has modes at −2 and 0, class B at +2 and +4 (all σ = 0.7);
 * the unconditional distribution is the equal mixture of all four.
 * Scores are exact: for a mixture, ∇log p(x) = Σᵢ rᵢ(x)·(−(x−μᵢ)/σᵢ²)
 * with responsibilities rᵢ. Guidance combines them as in classifier-free
 * guidance: s_cfg = s_uncond + w·(s_cond − s_uncond), so w = 0 is the
 * unconditional distribution, w = 1 is the pure conditional, and w > 1
 * samples the tilted density ∝ p_uncond^(1−w)·p_cond^w (sharper than the
 * conditional — guidance is not free). Sampling is seeded Langevin
 * dynamics against s_cfg. No neural denoiser is involved; this isolates
 * the guidance algebra every CFG sampler shares.
 */

export const GUIDANCE_CLASSES = Object.freeze({
  A: Object.freeze([
    Object.freeze({ weight: 0.5, mean: -2, sd: 0.7 }),
    Object.freeze({ weight: 0.5, mean: 0, sd: 0.7 }),
  ]),
  B: Object.freeze([
    Object.freeze({ weight: 0.5, mean: 2, sd: 0.7 }),
    Object.freeze({ weight: 0.5, mean: 4, sd: 0.7 }),
  ]),
});

export const GUIDANCE_LIMITS = Object.freeze({
  maxGuidance: 8,
  maxSamples: 1000,
  maxSteps: 2000,
});

function assertComponents(components, name) {
  if (!Array.isArray(components) || components.length === 0) {
    throw new RangeError(`${name} needs at least one mixture component.`);
  }
  for (const c of components) {
    if (![c.weight, c.mean, c.sd].every(Number.isFinite) || c.weight <= 0 || c.sd <= 0) {
      throw new RangeError(`${name} components need finite mean and positive weight/sd.`);
    }
  }
}

/** Exact score ∇ log p(x) of a Gaussian mixture at x. */
export function mixtureScore(x, components) {
  if (!Number.isFinite(x)) throw new RangeError("x must be finite.");
  assertComponents(components, "Mixture");
  let total = 0;
  let weighted = 0;
  for (const c of components) {
    const exponent = -((x - c.mean) ** 2) / (2 * c.sd * c.sd);
    const pdf = (c.weight / (c.sd * Math.sqrt(2 * Math.PI))) * Math.exp(exponent);
    total += pdf;
    weighted += pdf * (-(x - c.mean) / (c.sd * c.sd));
  }
  return total <= 0 ? 0 : weighted / total;
}

function scaled(components, factor) {
  return components.map((c) => ({ ...c, weight: c.weight * factor }));
}

/** Unconditional score: equal mixture of both classes. */
export function unconditionalScore(x) {
  return mixtureScore(x, [...scaled(GUIDANCE_CLASSES.A, 0.5), ...scaled(GUIDANCE_CLASSES.B, 0.5)]);
}

/** Class-conditional score for class "A" or "B". */
export function conditionalScore(x, classLabel) {
  if (classLabel !== "A" && classLabel !== "B") throw new RangeError('Class must be "A" or "B".');
  return mixtureScore(x, GUIDANCE_CLASSES[classLabel]);
}

/** Classifier-free guided score: s_uncond + w·(s_cond − s_uncond). */
export function guidedScore(x, classLabel, guidanceWeight) {
  if (!Number.isFinite(guidanceWeight) || guidanceWeight < 0 || guidanceWeight > GUIDANCE_LIMITS.maxGuidance) {
    throw new RangeError(`Guidance weight must be between 0 and ${GUIDANCE_LIMITS.maxGuidance}.`);
  }
  const uncond = unconditionalScore(x);
  const cond = conditionalScore(x, classLabel);
  return uncond + guidanceWeight * (cond - uncond);
}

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

/**
 * Seeded Langevin sampling against the guided score:
 * x ← x + step·s_cfg(x) + √(2·step)·ε. Deterministic per seed.
 */
export function sampleGuided({ guidanceWeight = 2, classLabel = "B", samples = 300, steps = 200, stepSize = 0.02, seed = 42 } = {}) {
  if (!Number.isFinite(guidanceWeight) || guidanceWeight < 0 || guidanceWeight > GUIDANCE_LIMITS.maxGuidance) {
    throw new RangeError(`Guidance weight must be between 0 and ${GUIDANCE_LIMITS.maxGuidance}.`);
  }
  if (classLabel !== "A" && classLabel !== "B") throw new RangeError('Class must be "A" or "B".');
  if (!Number.isInteger(samples) || samples < 10 || samples > GUIDANCE_LIMITS.maxSamples) {
    throw new RangeError(`Samples must be an integer between 10 and ${GUIDANCE_LIMITS.maxSamples}.`);
  }
  if (!Number.isInteger(steps) || steps < 10 || steps > GUIDANCE_LIMITS.maxSteps) {
    throw new RangeError(`Steps must be an integer between 10 and ${GUIDANCE_LIMITS.maxSteps}.`);
  }
  if (!Number.isFinite(stepSize) || stepSize <= 0 || stepSize > 0.2) {
    throw new RangeError("Step size must be between 0 (exclusive) and 0.2.");
  }
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw new RangeError("Seed must be a 32-bit unsigned integer.");

  const random = mulberry32(seed);
  const gaussian = () => {
    const u = Math.max(random(), 1e-12);
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random());
  };
  const noiseScale = Math.sqrt(2 * stepSize);
  const out = [];
  for (let i = 0; i < samples; i += 1) {
    let x = gaussian() * 2;
    for (let k = 0; k < steps; k += 1) {
      x += stepSize * guidedScore(x, classLabel, guidanceWeight) + noiseScale * gaussian();
    }
    out.push(x);
  }
  return out;
}

/** Summary statistics for a guided sample set against class B's region/modes. */
export function summarizeGuidance(samples, classLabel = "B") {
  if (!Array.isArray(samples) || samples.length === 0 || !samples.every(Number.isFinite)) {
    throw new RangeError("Guidance summary needs a non-empty finite sample array.");
  }
  const means = GUIDANCE_CLASSES[classLabel].map((c) => c.mean);
  const inClassRegion = samples.filter((x) => (classLabel === "B" ? x > 0.5 && x < 5.5 : x > -5.5 && x < 0.5)).length / samples.length;
  const nearModes = samples.filter((x) => means.some((m) => Math.abs(x - m) <= 1.05)).length / samples.length;
  const mean = samples.reduce((s, v) => s + v, 0) / samples.length;
  const sd = Math.sqrt(samples.reduce((s, v) => s + (v - mean) ** 2, 0) / samples.length);
  return { inClassRegion, nearModes, mean, sd, count: samples.length };
}
