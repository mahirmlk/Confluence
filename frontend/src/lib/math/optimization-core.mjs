const MAX_STEPS = 200;
const BOUNDS = Object.freeze({ curvature: [0.1, 10], start: 3, lr: [0.001, 2] });

export const OPTIMIZATION_METHODS = Object.freeze(["gd", "momentum", "adam"]);

const MOMENTUM_BETA = 0.9;
const ADAM_BETA1 = 0.9;
const ADAM_BETA2 = 0.999;
const ADAM_EPSILON = 1e-8;
const DIVERGENCE_LIMIT = 1e6;

function validateScalar(name, value, min, max) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number.`);
  }
  if (value < min || value > max) {
    throw new RangeError(`${name} must be between ${min} and ${max}.`);
  }
}

/**
 * Minimise f(x, y) = 0.5 * (a x^2 + b y^2) from a start point with
 * gradient descent, momentum (beta = 0.9) or Adam (beta1/beta2 standard,
 * bias-corrected). The optimum is (0, 0) with f = 0; unequal a and b
 * make elliptical contours where plain GD zig-zags.
 */
export function inspectOptimization(request) {
  if (!request || typeof request !== "object" || Array.isArray(request)) {
    throw new TypeError("Optimization request must be an object.");
  }
  const { a, b, startX, startY, method, lr, steps } = request;
  validateScalar("a", a, BOUNDS.curvature[0], BOUNDS.curvature[1]);
  validateScalar("b", b, BOUNDS.curvature[0], BOUNDS.curvature[1]);
  validateScalar("startX", startX, -BOUNDS.start, BOUNDS.start);
  validateScalar("startY", startY, -BOUNDS.start, BOUNDS.start);
  validateScalar("lr", lr, BOUNDS.lr[0], BOUNDS.lr[1]);
  if (!OPTIMIZATION_METHODS.includes(method)) {
    throw new RangeError(`Unknown method "${String(method)}". Expected one of: ${OPTIMIZATION_METHODS.join(", ")}.`);
  }
  if (!Number.isInteger(steps) || steps < 1 || steps > MAX_STEPS) {
    throw new RangeError(`steps must be an integer from 1 through ${MAX_STEPS}.`);
  }

  const value = (x, y) => 0.5 * (a * x * x + b * y * y);
  const gradient = (x, y) => [a * x, b * y];

  let x = startX;
  let y = startY;
  const velocity = [0, 0];
  const adamM = [0, 0];
  const adamV = [0, 0];

  const trajectory = [[x, y]];
  const losses = [value(x, y)];
  let diverged = false;

  for (let step = 1; step <= steps; step += 1) {
    const [gx, gy] = gradient(x, y);
    if (method === "gd") {
      x -= lr * gx;
      y -= lr * gy;
    } else if (method === "momentum") {
      velocity[0] = MOMENTUM_BETA * velocity[0] - lr * gx;
      velocity[1] = MOMENTUM_BETA * velocity[1] - lr * gy;
      x += velocity[0];
      y += velocity[1];
    } else {
      adamM[0] = ADAM_BETA1 * adamM[0] + (1 - ADAM_BETA1) * gx;
      adamM[1] = ADAM_BETA1 * adamM[1] + (1 - ADAM_BETA1) * gy;
      adamV[0] = ADAM_BETA2 * adamV[0] + (1 - ADAM_BETA2) * gx * gx;
      adamV[1] = ADAM_BETA2 * adamV[1] + (1 - ADAM_BETA2) * gy * gy;
      const biasCorrection1 = 1 - ADAM_BETA1 ** step;
      const biasCorrection2 = 1 - ADAM_BETA2 ** step;
      x -= lr * (adamM[0] / biasCorrection1) / (Math.sqrt(adamV[0] / biasCorrection2) + ADAM_EPSILON);
      y -= lr * (adamM[1] / biasCorrection1) / (Math.sqrt(adamV[1] / biasCorrection2) + ADAM_EPSILON);
    }
    const currentValue = value(x, y);
    if (!Number.isFinite(currentValue) || Math.abs(x) > DIVERGENCE_LIMIT || Math.abs(y) > DIVERGENCE_LIMIT) {
      diverged = true;
      trajectory.push([x, y]);
      losses.push(currentValue);
      break;
    }
    trajectory.push([x, y]);
    losses.push(currentValue);
  }

  const [finalGx, finalGy] = diverged ? [NaN, NaN] : gradient(x, y);

  return {
    a, b, startX, startY, method, lr, steps,
    trajectory,
    losses,
    finalPoint: [x, y],
    finalValue: value(x, y),
    finalGradientNorm: Math.hypot(finalGx, finalGy),
    diverged,
    stepsExecuted: trajectory.length - 1,
    conditionNumber: Math.max(a, b) / Math.min(a, b),
  };
}

export const OPTIMIZATION_LIMITS = Object.freeze({
  maxSteps: MAX_STEPS,
  curvatureMin: BOUNDS.curvature[0],
  curvatureMax: BOUNDS.curvature[1],
  startBound: BOUNDS.start,
  lrMin: BOUNDS.lr[0],
  lrMax: BOUNDS.lr[1],
});
