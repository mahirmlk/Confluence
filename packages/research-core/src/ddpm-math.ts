/**
 * Forward-diffusion arithmetic for the DDPM paper page.
 *
 * q(x_t | x_0) = 𝒩(√ᾱ_t·x_0, (1−ᾱ_t)·I), with ᾱ_t = Π_{s≤t}(1−β_s) for the
 * paper's linear β schedule (β₁ = 1e-4 … β_T = 0.02, T = 1000). The reverse
 * posterior q(x_{t−1} | x_t, x_0) is Gaussian with a closed-form mean.
 * These are exact formulas; no denoising network is trained or implied.
 */

export const DDPM_T = 1000;
export const DDPM_BETA_MIN = 1e-4;
export const DDPM_BETA_MAX = 0.02;

function assertTimestep(t: number, total: number): void {
  if (!Number.isInteger(t) || t < 0 || t > total) {
    throw new Error(`Timestep must be an integer between 0 and ${total}.`);
  }
}

/** Linear β schedule from the paper, length T. */
export function linearBetaSchedule(totalSteps = DDPM_T): number[] {
  if (!Number.isInteger(totalSteps) || totalSteps < 2 || totalSteps > 10000) {
    throw new Error("Total steps must be an integer between 2 and 10000.");
  }
  return Array.from({ length: totalSteps }, (_, i) =>
    DDPM_BETA_MIN + (i / (totalSteps - 1)) * (DDPM_BETA_MAX - DDPM_BETA_MIN));
}

/** ᾱ_t for timestep t (1-indexed; ᾱ_0 = 1). */
export function alphaBarAt(t: number, betas: number[]): number {
  assertTimestep(t, betas.length);
  let product = 1;
  for (let s = 0; s < t; s += 1) product *= 1 - betas[s];
  return product;
}

/** Signal-to-noise ratio ᾱ_t / (1 − ᾱ_t). */
export function signalToNoise(alphaBar: number): number {
  if (!Number.isFinite(alphaBar) || alphaBar < 0 || alphaBar > 1) {
    throw new Error("ᾱ must be between 0 and 1.");
  }
  return alphaBar === 1 ? Infinity : alphaBar / (1 - alphaBar);
}

/** One forward sample x_t = √ᾱ_t·x_0 + √(1−ᾱ_t)·ε for a given noise draw ε. */
export function forwardSample(x0: number, epsilon: number, alphaBar: number): number {
  if (!Number.isFinite(x0) || !Number.isFinite(epsilon)) {
    throw new Error("x0 and ε must be finite numbers.");
  }
  if (!Number.isFinite(alphaBar) || alphaBar < 0 || alphaBar > 1) {
    throw new Error("ᾱ must be between 0 and 1.");
  }
  return Math.sqrt(alphaBar) * x0 + Math.sqrt(1 - alphaBar) * epsilon;
}

/**
 * Posterior mean of q(x_{t−1} | x_t, x_0):
 * μ̃ = [√ᾱ_{t−1}·β_t/(1−ᾱ_t)]·x_0 + [√α_t·(1−ᾱ_{t−1})/(1−ᾱ_t)]·x_t,
 * with α_t = 1−β_t. At t = 1 the second coefficient is 0 and μ̃ = x_0.
 */
export function posteriorMean(xt: number, x0: number, t: number, betas: number[]): number {
  if (!Number.isFinite(xt) || !Number.isFinite(x0)) {
    throw new Error("x_t and x_0 must be finite numbers.");
  }
  if (!Number.isInteger(t) || t < 1 || t > betas.length) {
    throw new Error(`Timestep must be an integer between 1 and ${betas.length}.`);
  }
  const alphaT = 1 - betas[t - 1];
  const alphaBarT = alphaBarAt(t, betas);
  const alphaBarPrev = alphaBarAt(t - 1, betas);
  const denom = 1 - alphaBarT;
  if (denom <= 0) throw new Error("Degenerate posterior: ᾱ_t must be below 1 for t ≥ 1 in this schedule.");
  const coefX0 = (Math.sqrt(alphaBarPrev) * betas[t - 1]) / denom;
  const coefXt = (Math.sqrt(alphaT) * (1 - alphaBarPrev)) / denom;
  return coefX0 * x0 + coefXt * xt;
}
