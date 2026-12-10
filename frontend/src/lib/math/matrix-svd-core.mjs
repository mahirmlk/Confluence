const DIMENSION = 2;
const MAX_ENTRY_MAGNITUDE = 3;
const TOLERANCE = 1e-12;
const CIRCLE_SAMPLES = 24;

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

function canonicalZero(value) {
  return value === 0 ? 0 : value;
}

function applyMatrix(matrix, vector) {
  return [
    canonicalZero(matrix[0][0] * vector[0] + matrix[0][1] * vector[1]),
    canonicalZero(matrix[1][0] * vector[0] + matrix[1][1] * vector[1]),
  ];
}

function canonicalSign(vector) {
  const dominantIndex = Math.abs(vector[0]) >= Math.abs(vector[1]) ? 0 : 1;
  return vector[dominantIndex] < 0
    ? vector.map((component) => canonicalZero(-component))
    : vector.map(canonicalZero);
}

/** Unit eigenvector of a symmetric 2x2 [[p, q], [q, r]] for eigenvalue lambda, or null. */
function symmetricEigenvector(p, q, r, lambda) {
  // Diagonal case: eigenvectors are the coordinate axes.
  if (Math.abs(q) <= TOLERANCE) {
    if (Math.abs(lambda - p) <= Math.abs(lambda - r)) return [1, 0];
    return [0, 1];
  }
  const candidates = [
    [q, lambda - p],
    [lambda - r, q],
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
  return canonicalSign(best.map((component) => component / bestNorm));
}

function outerProduct(left, right) {
  return [
    [canonicalZero(left[0] * right[0]), canonicalZero(left[0] * right[1])],
    [canonicalZero(left[1] * right[0]), canonicalZero(left[1] * right[1])],
  ];
}

function addScaled(target, scale, term) {
  return [
    [target[0][0] + scale * term[0][0], target[0][1] + scale * term[0][1]],
    [target[1][0] + scale * term[1][0], target[1][1] + scale * term[1][1]],
  ];
}

export function inspectMatrixSvd(matrix) {
  validateMatrix(matrix);
  const [[a, b], [c, d]] = matrix;

  // A^T A eigenvalues give squared singular values (descending).
  const p = a * a + c * c;
  const q = a * b + c * d;
  const r = b * b + d * d;
  const trace = p + r;
  const determinant = p * r - q * q;
  const discriminant = Math.max(0, trace * trace / 4 - determinant);
  const root = Math.sqrt(discriminant);
  const lambda1 = Math.max(0, trace / 2 + root);
  const lambda2 = Math.max(0, trace / 2 - root);
  const sigma1 = Math.sqrt(lambda1);
  const sigma2 = Math.sqrt(lambda2);

  let v1 = symmetricEigenvector(p, q, r, lambda1);
  let v2 = symmetricEigenvector(p, q, r, lambda2);
  if (sigma1 <= TOLERANCE) {
    // Zero matrix: no preferred directions exist.
    v1 = null;
    v2 = null;
  } else if (!v1) {
    v1 = [1, 0];
  }
  if (v1 && !v2) {
    // Orthogonal complement (also correct for a repeated eigenvalue).
    v2 = canonicalSign([-v1[1], v1[0]]);
  } else if (v2 && !v1) {
    v1 = canonicalSign([-v2[1], v2[0]]);
  }
  if (v1 && v2 && Math.abs(v1[0] * v2[0] + v1[1] * v2[1]) > 1 - 1e-9) {
    // Repeated singular value (A^T A is a scalar multiple of I): the
    // eigensolver returned the same axis twice; take the complement.
    v2 = canonicalSign([-v1[1], v1[0]]);
  }

  const rightSingularVectors = v1 && v2 ? [v1, v2] : [null, null];

  let u1 = null;
  let u2 = null;
  // Signs are NOT canonicalized here: flipping u without v would negate
  // the sigma*u*v^T term and break the reconstruction. Consistency with
  // the chosen v is what makes A = U Sigma V^T hold.
  if (sigma1 > TOLERANCE && v1) {
    const image = applyMatrix(matrix, v1);
    u1 = image.map((component) => canonicalZero(component / sigma1));
  }
  if (sigma2 > TOLERANCE && v2 && rightSingularVectors[1]) {
    const image = applyMatrix(matrix, v2);
    u2 = image.map((component) => canonicalZero(component / sigma2));
  }
  if (u1 && !u2) {
    u2 = canonicalSign([-u1[1], u1[0]]);
  } else if (!u1 && u2) {
    u1 = canonicalSign([-u2[1], u2[0]]);
  }
  const leftSingularVectors = u1 && u2 ? [u1, u2] : [null, null];

  const zeroMatrix = [
    [0, 0],
    [0, 0],
  ];
  const rank1Reconstruction = u1 && v1
    ? outerProduct(u1, v1).map((row) => row.map((value) => canonicalZero(value * sigma1)))
    : zeroMatrix.map((row) => [...row]);
  const fullReconstruction = u1 && u2 && v1 && v2
    ? addScaled(rank1Reconstruction, sigma2, outerProduct(u2, v2)).map((row) => row.map(canonicalZero))
    : zeroMatrix.map((row) => [...row]);

  const reconstructionError = (candidate) => Math.hypot(
    candidate[0][0] - a, candidate[0][1] - b,
    candidate[1][0] - c, candidate[1][1] - d,
  );

  const frobeniusNorm = Math.hypot(a, b, c, d);
  const totalEnergy = lambda1 + lambda2;
  const energyFractions = totalEnergy <= TOLERANCE
    ? [null, null]
    : [lambda1 / totalEnergy, lambda2 / totalEnergy];

  const imageOfCircle = Array.from({ length: CIRCLE_SAMPLES + 1 }, (_, index) => {
    const angle = (2 * Math.PI * index) / CIRCLE_SAMPLES;
    return applyMatrix(matrix, [Math.cos(angle), Math.sin(angle)]);
  });
  const rank1ImageOfCircle = Array.from({ length: CIRCLE_SAMPLES + 1 }, (_, index) => {
    const angle = (2 * Math.PI * index) / CIRCLE_SAMPLES;
    const point = [Math.cos(angle), Math.sin(angle)];
    if (!u1 || !v1 || sigma1 <= TOLERANCE) return [0, 0];
    const coefficient = sigma1 * (point[0] * v1[0] + point[1] * v1[1]);
    return [canonicalZero(coefficient * u1[0]), canonicalZero(coefficient * u1[1])];
  });

  return {
    matrix: matrix.map((row) => [...row]),
    singularValues: [canonicalZero(sigma1), canonicalZero(sigma2)],
    energyFractions,
    conditionNumber: sigma2 <= TOLERANCE ? null : sigma1 / sigma2,
    isSingular: sigma2 <= TOLERANCE,
    frobeniusNorm,
    leftSingularVectors,
    rightSingularVectors,
    rank1Reconstruction,
    fullReconstruction,
    rank1ReconstructionError: reconstructionError(rank1Reconstruction),
    fullReconstructionError: reconstructionError(fullReconstruction),
    imageOfCircle,
    rank1ImageOfCircle,
  };
}

export const MATRIX_SVD_LIMITS = Object.freeze({
  dimension: DIMENSION,
  entryMagnitude: MAX_ENTRY_MAGNITUDE,
});
