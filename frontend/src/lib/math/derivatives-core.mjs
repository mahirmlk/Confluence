const COEFF_BOUND = 3;
const X_BOUND = 3;
const EPSILON = 1e-6;
const SAMPLE_COUNT = 41;

function validateScalar(name, value, bound) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number.`);
  }
  if (Math.abs(value) > bound) {
    throw new RangeError(`${name} must be between -${bound} and ${bound}.`);
  }
}

function canonical(value) {
  return value === 0 ? 0 : value;
}

/**
 * Cubic f(x) = a x^3 + b x^2 + c x + d inspected at a point x:
 * analytic derivatives, a central finite-difference check, tangent and
 * secant slopes, critical points of f' classified by f'', and curve
 * samples for plotting (exact values; the UI window may clip them).
 */
export function inspectDerivatives(request) {
  if (!request || typeof request !== "object" || Array.isArray(request)) {
    throw new TypeError("Derivatives request must be an object.");
  }
  const { a, b, c, d, x } = request;
  validateScalar("a", a, COEFF_BOUND);
  validateScalar("b", b, COEFF_BOUND);
  validateScalar("c", c, COEFF_BOUND);
  validateScalar("d", d, COEFF_BOUND);
  validateScalar("x", x, X_BOUND);

  const evaluate = (point) => (((a * point + b) * point + c) * point + d);
  const derivative = (point) => 3 * a * point * point + 2 * b * point + c;
  const secondDerivative = (point) => 6 * a * point + 2 * b;

  const fx = evaluate(x);
  const fpx = derivative(x);
  const fppx = secondDerivative(x);
  const fdDerivative = (evaluate(x + EPSILON) - evaluate(x - EPSILON)) / (2 * EPSILON);

  const secantHalfWidth = 0.5;
  const secantSlope = (evaluate(x + secantHalfWidth) - evaluate(x - secantHalfWidth)) / (2 * secantHalfWidth);

  // Critical points: roots of 3a x^2 + 2b x + c = 0.
  const criticalPoints = [];
  if (Math.abs(a) <= 1e-15) {
    if (Math.abs(b) > 1e-15) {
      const root = -c / (2 * b);
      const second = secondDerivative(root);
      criticalPoints.push({
        x: canonical(root),
        kind: second > 1e-12 ? "local-min" : second < -1e-12 ? "local-max" : "stationary",
      });
    }
  } else {
    const discriminant = 4 * b * b - 12 * a * c;
    if (discriminant > 1e-15) {
      const rootDiscriminant = Math.sqrt(discriminant);
      for (const sign of [1, -1]) {
        const root = (-2 * b + sign * rootDiscriminant) / (6 * a);
        const second = secondDerivative(root);
        criticalPoints.push({
          x: canonical(root),
          kind: second > 1e-12 ? "local-min" : second < -1e-12 ? "local-max" : "stationary",
        });
      }
      criticalPoints.sort((left, right) => left.x - right.x);
    } else if (discriminant >= -1e-15) {
      criticalPoints.push({ x: canonical(-2 * b / (6 * a)), kind: "stationary" });
    }
  }

  const samples = Array.from({ length: SAMPLE_COUNT }, (_, index) => {
    const point = -X_BOUND + (2 * X_BOUND * index) / (SAMPLE_COUNT - 1);
    return [canonical(point), canonical(evaluate(point))];
  });

  return {
    a, b, c, d, x,
    fx: canonical(fx),
    fpx: canonical(fpx),
    fppx: canonical(fppx),
    fdDerivative,
    fdDeviation: Math.abs(fdDerivative - fpx),
    secantSlope,
    secantHalfWidth,
    tangentIntercept: canonical(fx - fpx * x),
    criticalPoints,
    inflectionX: Math.abs(a) > 1e-15 ? canonical(-b / (3 * a)) : null,
    samples,
  };
}

export const DERIVATIVES_LIMITS = Object.freeze({
  coefficientBound: COEFF_BOUND,
  xBound: X_BOUND,
});
