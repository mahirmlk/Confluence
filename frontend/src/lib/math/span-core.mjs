const VECTOR_BOUND = 5;
const COEFF_BOUND = 3;
const TOLERANCE = 1e-12;

function validateVector(name, value) {
  if (!Array.isArray(value) || value.length !== 2) {
    throw new TypeError(`${name} must contain exactly 2 components.`);
  }
  for (const component of value) {
    if (typeof component !== "number" || !Number.isFinite(component)) {
      throw new TypeError(`${name} components must be finite numbers.`);
    }
    if (Math.abs(component) > VECTOR_BOUND) {
      throw new RangeError(`${name} components must be between -${VECTOR_BOUND} and ${VECTOR_BOUND}.`);
    }
  }
}

function validateScalar(name, value, bound) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number.`);
  }
  if (Math.abs(value) > bound) {
    throw new RangeError(`${name} must be between -${bound} and ${bound}.`);
  }
}

function canonicalZero(value) {
  return value === 0 ? 0 : value;
}

function combination(a, b, alpha, beta) {
  return [
    canonicalZero(alpha * a[0] + beta * b[0]),
    canonicalZero(alpha * a[1] + beta * b[1]),
  ];
}

/**
 * Span of two 2D vectors: alpha*a + beta*b for editable coefficients,
 * the parallelogram spanned in [-1,1]^2 coefficients, determinant as
 * signed area, linear independence, and target coordinates solved by
 * Cramer's rule (null when dependent, with on-line detection).
 */
export function inspectSpan(request) {
  if (!request || typeof request !== "object" || Array.isArray(request)) {
    throw new TypeError("Span request must be an object.");
  }
  const { a, b, alpha, beta, target } = request;
  validateVector("a", a);
  validateVector("b", b);
  validateVector("target", target);
  validateScalar("alpha", alpha, COEFF_BOUND);
  validateScalar("beta", beta, COEFF_BOUND);

  const determinant = canonicalZero(a[0] * b[1] - a[1] * b[0]);
  const isIndependent = Math.abs(determinant) > TOLERANCE;

  let coordinates = null;
  if (isIndependent) {
    coordinates = [
      canonicalZero((target[0] * b[1] - target[1] * b[0]) / determinant),
      canonicalZero((a[0] * target[1] - a[1] * target[0]) / determinant),
    ];
  }

  const crossATarget = canonicalZero(a[0] * target[1] - a[1] * target[0]);
  const onLineThroughA = Math.abs(crossATarget) <= 1e-9;

  const corners = [
    combination(a, b, 1, 1),
    combination(a, b, 1, -1),
    combination(a, b, -1, -1),
    combination(a, b, -1, 1),
  ];

  return {
    a: [...a],
    b: [...b],
    alpha,
    beta,
    target: [...target],
    combination: combination(a, b, alpha, beta),
    determinant,
    area: Math.abs(determinant),
    isIndependent,
    coordinates,
    reconstructedTarget: coordinates ? combination(a, b, coordinates[0], coordinates[1]) : null,
    onLineThroughA,
    corners,
  };
}

export const SPAN_LIMITS = Object.freeze({
  vectorBound: VECTOR_BOUND,
  coefficientBound: COEFF_BOUND,
});
