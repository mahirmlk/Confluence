/**
 * Scalar Jacobian illustration for the ResNet paper page.
 *
 * Each block is modeled by a single number `a`: the derivative of the
 * block's learned branch F with respect to its input. A plain stack then
 * multiplies gradients by a^L after L blocks, while a residual stack
 * (y = x + F(x)) multiplies by (1 + a)^L because the identity shortcut
 * contributes its own derivative of 1. This is an exact scalar model of
 * that mechanism — not a trained network and not benchmark evidence.
 */

export interface GradientTraceRow {
  depth: number;
  plain: number;
  residual: number;
}

function assertDepth(depth: number): void {
  if (!Number.isInteger(depth) || depth < 0 || depth > 200) {
    throw new Error("Depth must be an integer between 0 and 200.");
  }
}

function assertJacobian(jacobian: number): void {
  if (!Number.isFinite(jacobian) || jacobian < -0.95 || jacobian > 0.95) {
    throw new Error("Per-block Jacobian must be between -0.95 and 0.95.");
  }
}

/** Gradient multiplier of a stack of `depth` identical blocks. */
export function gradientFactor(depth: number, jacobian: number, residual: boolean): number {
  assertDepth(depth);
  assertJacobian(jacobian);
  return residual ? (1 + jacobian) ** depth : jacobian ** depth;
}

/** Plain and residual multipliers for every depth up to `maxDepth`. */
export function gradientTrace(maxDepth: number, jacobian: number): GradientTraceRow[] {
  assertDepth(maxDepth);
  assertJacobian(jacobian);
  const rows: GradientTraceRow[] = [];
  for (let depth = 0; depth <= maxDepth; depth += 1) {
    rows.push({
      depth,
      plain: gradientFactor(depth, jacobian, false),
      residual: gradientFactor(depth, jacobian, true),
    });
  }
  return rows;
}

/** Forward pass of one residual block: identity shortcut plus learned branch. */
export function residualBlockForward(input: number, learnedBranch: number): number {
  if (!Number.isFinite(input) || !Number.isFinite(learnedBranch)) {
    throw new Error("Residual block inputs must be finite numbers.");
  }
  return input + learnedBranch;
}

/** Forward pass of one plain block: learned branch only. */
export function plainBlockForward(learnedBranch: number): number {
  if (!Number.isFinite(learnedBranch)) {
    throw new Error("Plain block input must be a finite number.");
  }
  return learnedBranch;
}
