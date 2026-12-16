import { createRandom } from "./diffusion-core.mjs";

/**
 * Conditional-flow-matching kernel for 2D Gaussian-mixture targets.
 *
 * Path: x_t = (1 - t) x_0 + t x_1, with x_0 ~ N(0, I) and x_1 drawn from a
 * Gaussian mixture with shared isotropic variance sigma^2 I. The conditional
 * velocity u = x_1 - x_0 has an exact marginal expectation
 * v(x, t) = E[x_1 - x_0 | x_t = x], computable in closed form because every
 * component pair (x_0, x_1) is jointly Gaussian. Particles are integrated
 * with Euler or midpoint (RK2) steps. Nothing here is a trained network:
 * the field is the analytic optimum for this declared toy problem.
 */

export const FLOW_LIMITS = Object.freeze({
  minSteps: 8,
  maxSteps: 64,
  minParticles: 32,
  maxParticles: 512,
  minSeed: 0,
  maxSeed: 9_999,
});

export const FLOW_TARGETS = Object.freeze({
  "two-blobs": Object.freeze({
    label: "Two blobs",
    means: Object.freeze([[ -2, 0 ], [ 2, 0 ]].map((row) => Object.freeze(row))),
    weights: Object.freeze([0.5, 0.5]),
    sigma: 0.6,
  }),
  "shifted-blob": Object.freeze({
    label: "One shifted blob",
    means: Object.freeze([[1.5, 1]] .map((row) => Object.freeze(row))),
    weights: Object.freeze([1]),
    sigma: 0.7,
  }),
});

export const FLOW_METHODS = Object.freeze(["euler", "midpoint"]);

function normal(random) {
  const u1 = Math.max(random(), Number.EPSILON);
  const u2 = random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function resolveTarget(targetId) {
  const target = FLOW_TARGETS[targetId];
  if (!target) {
    throw new RangeError(`Unknown flow target "${String(targetId)}". Expected one of: ${Object.keys(FLOW_TARGETS).join(", ")}.`);
  }
  return target;
}

export function validateFlowOptions(options) {
  if (!options || typeof options !== "object" || Array.isArray(options)) {
    throw new RangeError("Flow-matching options must be an object.");
  }
  const { targetId, particleCount, steps, method, seed } = options;
  resolveTarget(targetId);
  if (!Number.isInteger(particleCount) || particleCount < FLOW_LIMITS.minParticles || particleCount > FLOW_LIMITS.maxParticles) {
    throw new RangeError(`Particle count must be an integer from ${FLOW_LIMITS.minParticles} through ${FLOW_LIMITS.maxParticles}.`);
  }
  if (!Number.isInteger(steps) || steps < FLOW_LIMITS.minSteps || steps > FLOW_LIMITS.maxSteps) {
    throw new RangeError(`Integration steps must be an integer from ${FLOW_LIMITS.minSteps} through ${FLOW_LIMITS.maxSteps}.`);
  }
  if (!FLOW_METHODS.includes(method)) {
    throw new RangeError(`Integration method must be one of: ${FLOW_METHODS.join(", ")}.`);
  }
  if (!Number.isInteger(seed) || seed < FLOW_LIMITS.minSeed || seed > FLOW_LIMITS.maxSeed) {
    throw new RangeError(`Seed must be an integer from ${FLOW_LIMITS.minSeed} through ${FLOW_LIMITS.maxSeed}.`);
  }
  return { targetId, particleCount, steps, method, seed };
}

/**
 * Exact marginal velocity v(x, t) = E[x_1 - x_0 | x_t = x] for the declared
 * target. Component posterior weights use equal-variance Gaussians, so the
 * shared variance cancels between components except through the weights.
 */
export function flowVelocity(point, t, target) {
  if (!Array.isArray(point) || point.length !== 2 || !point.every(Number.isFinite)) {
    throw new RangeError("Velocity field needs a finite 2D point.");
  }
  if (!Number.isFinite(t) || t < 0 || t > 1) {
    throw new RangeError("Flow time t must be between 0 and 1.");
  }
  const sigma2 = target.sigma ** 2;
  const variance = (1 - t) ** 2 + (t ** 2) * sigma2;
  const covariance = t * sigma2 - (1 - t);
  const gain = covariance / variance;

  const logWeights = target.means.map((mean, index) => {
    const dx = point[0] - t * mean[0];
    const dy = point[1] - t * mean[1];
    return Math.log(target.weights[index]) - (dx * dx + dy * dy) / (2 * variance);
  });
  const maximum = Math.max(...logWeights);
  const unnormalized = logWeights.map((value) => Math.exp(value - maximum));
  const total = unnormalized.reduce((sum, value) => sum + value, 0);

  let vx = 0;
  let vy = 0;
  target.means.forEach((mean, index) => {
    const posterior = unnormalized[index] / total;
    vx += posterior * (mean[0] + gain * (point[0] - t * mean[0]));
    vy += posterior * (mean[1] + gain * (point[1] - t * mean[1]));
  });
  return [vx, vy];
}

function integrateParticle(start, steps, method, target) {
  const path = [ [...start] ];
  let point = [...start];
  const dt = 1 / steps;
  for (let step = 0; step < steps; step += 1) {
    const t = step * dt;
    if (method === "euler") {
      const velocity = flowVelocity(point, t, target);
      point = [point[0] + dt * velocity[0], point[1] + dt * velocity[1]];
    } else {
      const first = flowVelocity(point, t, target);
      const midpoint = [point[0] + (dt / 2) * first[0], point[1] + (dt / 2) * first[1]];
      const second = flowVelocity(midpoint, t + dt / 2, target);
      point = [point[0] + dt * second[0], point[1] + dt * second[1]];
    }
    path.push([...point]);
  }
  return path;
}

function summarize(points) {
  const count = points.length;
  const mean = [0, 1].map((dim) => points.reduce((sum, point) => sum + point[dim], 0) / count);
  const stdDev = [0, 1].map((dim) => Math.sqrt(
    points.reduce((sum, point) => sum + (point[dim] - mean[dim]) ** 2, 0) / count,
  ));
  return { count, mean, stdDev };
}

function theoreticalTargetSummary(target) {
  const mean = [0, 1].map((dim) => target.means.reduce(
    (sum, component, index) => sum + target.weights[index] * component[dim], 0,
  ));
  const stdDev = [0, 1].map((dim) => Math.sqrt(target.means.reduce(
    (sum, component, index) => sum + target.weights[index] * (target.sigma ** 2 + (component[dim] - mean[dim]) ** 2),
    0,
  )));
  return { mean, stdDev };
}

export function runFlowMatchingExperiment(options) {
  const config = validateFlowOptions(options);
  const target = resolveTarget(config.targetId);
  const random = createRandom(config.seed);
  const starts = Array.from({ length: config.particleCount }, () => [normal(random), normal(random)]);

  const paths = starts.map((start) => integrateParticle(start, config.steps, config.method, target));
  const finalPoints = paths.map((path) => path[path.length - 1]);

  // Velocity-field samples for display at t = 0.5 on a fixed coarse grid.
  const fieldGrid = [];
  for (let gx = -3; gx <= 3; gx += 1) {
    for (let gy = -3; gy <= 3; gy += 1) {
      const point = [gx, gy];
      fieldGrid.push({ point, velocity: flowVelocity(point, 0.5, target) });
    }
  }

  return {
    config: { ...config },
    target: {
      id: config.targetId,
      label: target.label,
      means: target.means.map((row) => [...row]),
      weights: [...target.weights],
      sigma: target.sigma,
    },
    starts,
    // First 64 full paths are returned for playback; every particle still
    // contributes to finalPoints and the summaries.
    trajectories: paths.slice(0, 64),
    finalPoints,
    fieldGrid,
    sourceSummary: summarize(starts),
    finalSummary: summarize(finalPoints),
    targetSummary: theoreticalTargetSummary(target),
  };
}
