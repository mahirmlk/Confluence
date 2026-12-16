/**
 * Analytic 1-D VAE toy: posterior q(z|x) = N(mu, exp(logvar)), prior
 * N(0,1), decoder p(x|z) = N(z, decoderSigma^2) (identity decoder mean).
 * The expected reconstruction log-likelihood is closed form:
 *   E_q[(x-z)^2] = (x-mu)^2 + exp(logvar),
 * so the ELBO is exact arithmetic — no sampling noise in the objective.
 * Sampling (reparameterization z = mu + sigma*eps) is shown separately.
 * This is a one-data-point analytic model, not a trained VAE network.
 */

export const VAE_LIMITS = Object.freeze({
  muRange: [-6, 6],
  logvarRange: [-8, 3],
  decoderSigmaRange: [0.05, 3],
});

function assertFinite(name, value) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new RangeError(`${name} must be a finite number.`);
  }
  return value;
}

/** KL( N(mu, exp(logvar)) || N(0,1) ) = 0.5*(mu^2 + exp(logvar) - 1 - logvar). */
export function klToStandardNormal(mu, logvar) {
  assertFinite("mu", mu);
  assertFinite("logvar", logvar);
  if (logvar < VAE_LIMITS.logvarRange[0] || logvar > VAE_LIMITS.logvarRange[1]) {
    throw new RangeError(`logvar must be between ${VAE_LIMITS.logvarRange[0]} and ${VAE_LIMITS.logvarRange[1]}.`);
  }
  return 0.5 * (mu * mu + Math.exp(logvar) - 1 - logvar);
}

/** Reparameterized sample z = mu + exp(logvar/2) * eps. */
export function reparameterize(mu, logvar, epsilon) {
  assertFinite("mu", mu);
  assertFinite("logvar", logvar);
  assertFinite("epsilon", epsilon);
  return mu + Math.exp(logvar / 2) * epsilon;
}

/**
 * Exact ELBO for one data point x under the identity-mean decoder:
 * E_q[log N(x; z, s^2)] - KL(q||p), with the expectation in closed form.
 */
export function variationalElbo(x, mu, logvar, decoderSigma = 0.5) {
  assertFinite("x", x);
  assertFinite("decoderSigma", decoderSigma);
  if (decoderSigma < VAE_LIMITS.decoderSigmaRange[0] || decoderSigma > VAE_LIMITS.decoderSigmaRange[1]) {
    throw new RangeError(`Decoder sigma must be between ${VAE_LIMITS.decoderSigmaRange[0]} and ${VAE_LIMITS.decoderSigmaRange[1]}.`);
  }
  const variance = Math.exp(logvar);
  const expectedSquaredError = (x - mu) ** 2 + variance;
  const expectedLogLikelihood = -0.5 * Math.log(2 * Math.PI * decoderSigma ** 2)
    - expectedSquaredError / (2 * decoderSigma ** 2);
  const kl = klToStandardNormal(mu, logvar);
  return { elbo: expectedLogLikelihood - kl, expectedLogLikelihood, kl };
}

/**
 * Deterministic coarse-to-fine grid maximization of the ELBO over
 * (mu, logvar) for one data point. Returns the best cell found.
 */
export function optimizePosterior(x, decoderSigma = 0.5) {
  assertFinite("x", x);
  let best = null;
  const evaluate = (mu, logvar) => {
    const { elbo, expectedLogLikelihood, kl } = variationalElbo(x, mu, logvar, decoderSigma);
    if (!best || elbo > best.elbo) best = { mu, logvar, elbo, expectedLogLikelihood, kl };
  };
  for (let mu = x - 3; mu <= x + 3.0001; mu += 0.1) {
    for (let logvar = -4; logvar <= 1.0001; logvar += 0.25) evaluate(mu, logvar);
  }
  // Local refinement around the coarse optimum.
  const centerMu = best.mu;
  const centerLogvar = best.logvar;
  for (let dMu = -0.1; dMu <= 0.1001; dMu += 0.01) {
    for (let dLv = -0.25; dLv <= 0.2501; dLv += 0.025) evaluate(centerMu + dMu, centerLogvar + dLv);
  }
  return best;
}
