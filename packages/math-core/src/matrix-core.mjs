const DIMENSION = 2;
const MAX_ENTRY_MAGNITUDE = 3;
const MAX_VECTOR_COMPONENT_MAGNITUDE = 5;
const TOLERANCE = 1e-12;
const AXIS_SAMPLES = Object.freeze([-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2]);

function validateMatrix(value) {
  if (!Array.isArray(value) || value.length !== DIMENSION
    || value.some((row) => !Array.isArray(row) || row.length !== DIMENSION)) {
    throw new TypeError(`matrix must contain exactly ${DIMENSION} rows of ${DIMENSION} entries.`);
  }
  for (const row of value) {
    for (const entry of row) {
      if (typeof entry !== "number" || !Number.isFinite(entry)) {
        throw new TypeError("matrix entries must be finite numbers.");
      }
      if (Math.abs(entry) > MAX_ENTRY_MAGNITUDE) {
        throw new RangeError(`matrix entries must be between -${MAX_ENTRY_MAGNITUDE} and ${MAX_ENTRY_MAGNITUDE}.`);
      }
    }
  }
}

function validateVector(value) {
  if (!Array.isArray(value) || value.length !== DIMENSION) {
    throw new TypeError(`vector must contain exactly ${DIMENSION} components.`);
  }
  for (const component of value) {
    if (typeof component !== "number" || !Number.isFinite(component)) {
      throw new TypeError("vector components must be finite numbers.");
    }
    if (Math.abs(component) > MAX_VECTOR_COMPONENT_MAGNITUDE) {
      throw new RangeError(`vector components must be between -${MAX_VECTOR_COMPONENT_MAGNITUDE} and ${MAX_VECTOR_COMPONENT_MAGNITUDE}.`);
    }
  }
}

function canonicalZero(value) {
  return value === 0 ? 0 : value;
}

function applyMatrix(matrix, vector) {
  return [
    canonicalZero(matrix[0][0] * vector[0] + matrix[0][1] * vector[1]),
    canonicalZero(matrix[1][0] * vector[0] + matrix[1][1] * vector[1]),
  ];
}

function eigenvectorFor(matrix, lambda) {
  const [[a, b], [c, d]] = matrix;
  const candidates = [
    [b, lambda - a],
    [lambda - d, c],
  ];
  let best = null;
  let bestNorm = TOLERANCE;
  for (const candidate of candidates) {
    const norm = Math.hypot(...candidate);
    if (norm > bestNorm) {
      best = candidate;
      bestNorm = norm;
    }
  }
  if (!best) return null;
  const unit = best.map((component) => canonicalZero(component / bestNorm));
  // Canonical sign: the largest-magnitude component is positive, so the
  // same eigenspace always renders with the same arrow direction.
  const dominantIndex = Math.abs(unit[0]) >= Math.abs(unit[1]) ? 0 : 1;
  if (unit[dominantIndex] < 0) return unit.map((component) => canonicalZero(-component));
  return unit;
}

export function inspectMatrixTransform(matrix, vector) {
  validateMatrix(matrix);
  validateVector(vector);

  const [[a, b], [c, d]] = matrix;
  const transformedVector = applyMatrix(matrix, vector);
  const determinant = canonicalZero(a * d - b * c);
  const trace = canonicalZero(a + d);
  const frobeniusNorm = Math.hypot(a, b, c, d);

  const inverse = Math.abs(determinant) <= TOLERANCE
    ? null
    : [
      [canonicalZero(d / determinant), canonicalZero(-b / determinant)],
      [canonicalZero(-c / determinant), canonicalZero(a / determinant)],
    ];

  let inverseCheckMaxDeviation = null;
  if (inverse) {
    const product = [
      applyMatrix(matrix, [inverse[0][0], inverse[1][0]]),
      applyMatrix(matrix, [inverse[0][1], inverse[1][1]]),
    ];
    // product[column][row] layout: compare against the identity columns.
    inverseCheckMaxDeviation = Math.max(
      Math.abs(product[0][0] - 1),
      Math.abs(product[0][1]),
      Math.abs(product[1][0]),
      Math.abs(product[1][1] - 1),
    );
  }

  const rank = frobeniusNorm <= TOLERANCE ? 0 : Math.abs(determinant) <= TOLERANCE ? 1 : 2;

  const discriminant = trace * trace - 4 * determinant;
  let eigenvalues;
  let eigenvectors;
  if (discriminant > TOLERANCE) {
    const root = Math.sqrt(discriminant);
    const first = (trace + root) / 2;
    const second = (trace - root) / 2;
    eigenvalues = { kind: "distinct-real", values: [first, second] };
    eigenvectors = [eigenvectorFor(matrix, first), eigenvectorFor(matrix, second)];
  } else if (discriminant < -TOLERANCE) {
    eigenvalues = {
      kind: "complex",
      real: trace / 2,
      imaginary: Math.sqrt(-discriminant) / 2,
    };
    eigenvectors = [null, null];
  } else {
    const repeated = trace / 2;
    eigenvalues = { kind: "repeated-real", values: [repeated, repeated] };
    const isScalarMatrix = Math.abs(b) <= TOLERANCE && Math.abs(c) <= TOLERANCE
      && Math.abs(a - d) <= TOLERANCE;
    const only = isScalarMatrix ? null : eigenvectorFor(matrix, repeated);
    eigenvectors = [only, only];
  }

  const axisImages = {
    x: AXIS_SAMPLES.map((t) => applyMatrix(matrix, [t, 0])),
    y: AXIS_SAMPLES.map((t) => applyMatrix(matrix, [0, t])),
  };

  return {
    matrix: matrix.map((row) => [...row]),
    vector: [...vector],
    transformedVector,
    rowProducts: [...transformedVector],
    determinant,
    trace,
    rank,
    isSingular: inverse === null,
    inverse,
    inverseCheckMaxDeviation,
    frobeniusNorm,
    eigenvalues,
    eigenvectors,
    axisImages,
  };
}

export function formatMatrix(matrix) {
  return `[[${matrix[0].map((value) => Number(value.toFixed(4))).join(", ")}], [${matrix[1].map((value) => Number(value.toFixed(4))).join(", ")}]]`;
}

export const MATRIX_LIMITS = Object.freeze({
  dimension: DIMENSION,
  entryMagnitude: MAX_ENTRY_MAGNITUDE,
  vectorComponentMagnitude: MAX_VECTOR_COMPONENT_MAGNITUDE,
});
