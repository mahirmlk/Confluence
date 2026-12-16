const BOUND = 3;
const EPSILON = 1e-6;
const GRID_POINTS = Object.freeze([-3, -2.4, -1.8, -1.2, -0.6, 0, 0.6, 1.2, 1.8, 2.4, 3]);

function validateScalar(name, value, min, max) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number.`);
  }
  if (value < min || value > max) {
    throw new RangeError(`${name} must be between ${min} and ${max}.`);
  }
}

function canonical(value) {
  return value === 0 ? 0 : value;
}

/**
 * Quadratic f(x, y) = a x^2 + b xy + c y^2 + d x + e y inspected at (x, y):
 * gradient (partial derivatives), constant Hessian, its determinant and
 * classification, stationary point, directional derivative along theta,
 * finite-difference checks for both partials, and an 11x11 sample grid
 * for heatmap plotting (exact values; the UI may clip the colour scale).
 */
export function inspectMultivariable(request) {
  if (!request || typeof request !== "object" || Array.isArray(request)) {
    throw new TypeError("Multivariable request must be an object.");
  }
  const { a, b, c, d, e, x, y, thetaDeg } = request;
  for (const [name, value] of [["a", a], ["b", b], ["c", c], ["d", d], ["e", e]]) {
    validateScalar(name, value, -BOUND, BOUND);
  }
  validateScalar("x", x, -BOUND, BOUND);
  validateScalar("y", y, -BOUND, BOUND);
  validateScalar("thetaDeg", thetaDeg, 0, 360);

  const evaluate = (px, py) => a * px * px + b * px * py + c * py * py + d * px + e * py;

  const fx = evaluate(x, y);
  const partialX = 2 * a * x + b * y + d;
  const partialY = b * x + 2 * c * y + e;

  const fdPartialX = (evaluate(x + EPSILON, y) - evaluate(x - EPSILON, y)) / (2 * EPSILON);
  const fdPartialY = (evaluate(x, y + EPSILON) - evaluate(x, y - EPSILON)) / (2 * EPSILON);

  const hessian = [[2 * a, b], [b, 2 * c]];
  const determinant = canonical(hessian[0][0] * hessian[1][1] - hessian[0][1] * hessian[1][0]);
  const trace = canonical(hessian[0][0] + hessian[1][1]);

  let classification;
  if (Math.abs(determinant) <= 1e-15) classification = "degenerate";
  else if (determinant < 0) classification = "saddle";
  else classification = hessian[0][0] > 0 ? "local-min" : "local-max";

  let stationaryPoint = null;
  if (Math.abs(determinant) > 1e-15) {
    stationaryPoint = [
      canonical(((-d) * hessian[1][1] - hessian[0][1] * (-e)) / determinant),
      canonical((hessian[0][0] * (-e) - (-d) * hessian[1][0]) / determinant),
    ];
  }

  const theta = (thetaDeg * Math.PI) / 180;
  const direction = [Math.cos(theta), Math.sin(theta)];
  const directionalDerivative = partialX * direction[0] + partialY * direction[1];

  const samples = [];
  for (const gy of GRID_POINTS) {
    for (const gx of GRID_POINTS) {
      samples.push([gx, gy, canonical(evaluate(gx, gy))]);
    }
  }

  return {
    a, b, c, d, e, x, y, thetaDeg,
    fx: canonical(fx),
    gradient: [canonical(partialX), canonical(partialY)],
    gradientNorm: Math.hypot(partialX, partialY),
    hessian,
    hessianDeterminant: determinant,
    hessianTrace: trace,
    classification,
    stationaryPoint,
    directionalDerivative,
    direction: direction.map(canonical),
    fdPartialX,
    fdPartialY,
    fdDeviationX: Math.abs(fdPartialX - partialX),
    fdDeviationY: Math.abs(fdPartialY - partialY),
    samples,
  };
}

export const MULTIVARIABLE_LIMITS = Object.freeze({
  bound: BOUND,
  gridPoints: GRID_POINTS.length,
});
