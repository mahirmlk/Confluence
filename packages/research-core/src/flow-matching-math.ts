/**
 * Conditional optimal-transport path arithmetic for the flow-matching page.
 *
 * Flow matching learns a velocity field v_t(x) transporting a simple
 * source distribution (here a Gaussian) to the data distribution. With
 * the conditional OT path, x_t = (1−t)·x_0 + t·x_1 for a coupled pair
 * (x_0, x_1), and the conditional velocity is constant: u_t(x_t) = x_1 − x_0.
 * Because the conditional velocity is constant in t, Euler integration of
 * the conditional field lands exactly on x_1 for any step count — a
 * checkable property of this path, not of learned fields in general.
 * (Distinct from diffusion's SDE/noise schedule and from normalizing
 * flows' invertible transforms with change-of-variables likelihoods.)
 */

export type Vec2 = [number, number];

function assertVec2(value: Vec2, name: string): void {
  if (!Array.isArray(value) || value.length !== 2 || !value.every((v) => Number.isFinite(v))) {
    throw new Error(`${name} must be a finite [x, y] pair.`);
  }
}

function assertTime(t: number): void {
  if (!Number.isFinite(t) || t < 0 || t > 1) throw new Error("Time t must be between 0 and 1.");
}

/** Conditional OT interpolation (1−t)·x0 + t·x1. */
export function conditionalPath(x0: Vec2, x1: Vec2, t: number): Vec2 {
  assertVec2(x0, "x0");
  assertVec2(x1, "x1");
  assertTime(t);
  return [(1 - t) * x0[0] + t * x1[0], (1 - t) * x0[1] + t * x1[1]];
}

/** Conditional velocity along the OT path: x1 − x0, constant in t. */
export function conditionalVelocity(x0: Vec2, x1: Vec2): Vec2 {
  assertVec2(x0, "x0");
  assertVec2(x1, "x1");
  return [x1[0] - x0[0], x1[1] - x0[1]];
}

/** Midpoint-rule integration of a velocity field v(t, x) from t=0 to t=1. */
export function integrateMidpoint(start: Vec2, velocityAt: (t: number, point: Vec2) => Vec2, steps: number): Vec2 {
  assertVec2(start, "Start");
  if (!Number.isInteger(steps) || steps < 1 || steps > 10000) {
    throw new Error("Steps must be an integer between 1 and 10000.");
  }
  let point: Vec2 = [...start];
  const dt = 1 / steps;
  for (let s = 0; s < steps; s += 1) {
    const t = s * dt;
    const mid = velocityAt(t + dt / 2, point);
    assertVec2(mid, "Midpoint velocity");
    point = [point[0] + dt * mid[0], point[1] + dt * mid[1]];
  }
  return point;
}

/** Deterministic mulberry32 PRNG for reproducible demo particles. */
export function mulberry32(seed: number): () => number {
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
    throw new Error("Seed must be a 32-bit unsigned integer.");
  }
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let z = state;
    z = Math.imul(z ^ (z >>> 15), z | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}

/** Seeded source/target particle pairs: x0 ~ N(0, I) (Box–Muller), x1 = x0 shifted/scaled by the demo's fixed affine map. */
export function makeParticlePairs(count: number, seed: number): Array<{ x0: Vec2; x1: Vec2 }> {
  if (!Number.isInteger(count) || count < 1 || count > 512) {
    throw new Error("Particle count must be an integer between 1 and 512.");
  }
  const random = mulberry32(seed);
  const gaussian = (): number => {
    const u = Math.max(random(), 1e-12);
    const v = random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  return Array.from({ length: count }, () => {
    const x0: Vec2 = [gaussian(), gaussian()];
    const x1: Vec2 = [2 + 1.5 * x0[0], -1 + 0.5 * x0[1]];
    return { x0, x1 };
  });
}
