"use client";

import { useEffect, useMemo, useRef, useState } from "react";

/**
 * Hero signature: a live decision-boundary playground.
 * Two interleaving moons are generated from a fixed seed; a logistic
 * model (linear or quadratic features) is fit by gradient descent in
 * the browser on every control change. The shaded field is the model's
 * own probability output and the accuracy readout is computed on the
 * displayed points — nothing here is pre-rendered or illustrative.
 */

function mulberry32(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let z = state;
    z = Math.imul(z ^ (z >>> 15), z | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}

interface DemoPoint { x: number; y: number; label: 0 | 1 }

function makeMoons(noise: number, seed = 42): DemoPoint[] {
  const random = mulberry32(seed);
  const gauss = () => {
    const u = Math.max(random(), 1e-12);
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random());
  };
  const points: DemoPoint[] = [];
  for (let i = 0; i < 60; i += 1) {
    const a0 = (i / 59) * Math.PI;
    points.push({
      x: Math.cos(a0) - 0.4 + gauss() * noise,
      y: Math.sin(a0) + gauss() * noise,
      label: 0,
    });
    const a1 = Math.PI + (i / 59) * Math.PI;
    points.push({
      x: Math.cos(a1) + 0.4 + gauss() * noise,
      y: Math.sin(a1) - 0.4 + gauss() * noise,
      label: 1,
    });
  }
  return points;
}

function featuresOf(x: number, y: number, quadratic: boolean): number[] {
  return quadratic ? [x, y, x * x, x * y, y * y] : [x, y];
}

function fitLogistic(points: DemoPoint[], quadratic: boolean) {
  const width = quadratic ? 5 : 2;
  const weights = Array(width).fill(0);
  let bias = 0;
  const lr = 0.4;
  for (let iter = 0; iter < 300; iter += 1) {
    const grads = Array(width).fill(0);
    let gradBias = 0;
    for (const point of points) {
      const feats = featuresOf(point.x, point.y, quadratic);
      const z = bias + feats.reduce((sum, v, j) => sum + v * weights[j], 0);
      const p = 1 / (1 + Math.exp(-z));
      const error = p - point.label;
      grads.forEach((_, j) => { grads[j] += (error * feats[j]) / points.length; });
      gradBias += error / points.length;
    }
    weights.forEach((_, j) => { weights[j] -= lr * grads[j]; });
    bias -= lr * gradBias;
  }
  const predict = (x: number, y: number) => {
    const feats = featuresOf(x, y, quadratic);
    const z = bias + feats.reduce((sum, v, j) => sum + v * weights[j], 0);
    return 1 / (1 + Math.exp(-z));
  };
  const accuracy = points.reduce((sum, point) => sum + ((predict(point.x, point.y) >= 0.5 ? 1 : 0) === point.label ? 1 : 0), 0) / points.length;
  return { predict, accuracy };
}

export function BoundaryPlayground() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [noise, setNoise] = useState(0.15);
  const [quadratic, setQuadratic] = useState(true);

  const { points, accuracy } = useMemo(() => {
    const pts = makeMoons(noise);
    const model = fitLogistic(pts, quadratic);
    return { points: pts, accuracy: model.accuracy, predict: model.predict };
  }, [noise, quadratic]);

  const model = useMemo(() => fitLogistic(points, quadratic), [points, quadratic]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const width = canvas.width;
    const height = canvas.height;
    const xMin = -1.8, xMax = 1.8, yMin = -1.4, yMax = 1.6;
    const toPxX = (x: number) => ((x - xMin) / (xMax - xMin)) * width;
    const toPxY = (y: number) => height - ((y - yMin) / (yMax - yMin)) * height;
    ctx.clearRect(0, 0, width, height);
    // Probability field on a coarse grid.
    const cols = 72;
    const rows = 45;
    const cellW = width / cols;
    const cellH = height / rows;
    for (let gy = 0; gy < rows; gy += 1) {
      for (let gx = 0; gx < cols; gx += 1) {
        const x = xMin + ((gx + 0.5) / cols) * (xMax - xMin);
        const y = yMax - ((gy + 0.5) / rows) * (yMax - yMin);
        const p = model.predict(x, y);
        const strength = Math.abs(p - 0.5) * 2;
        ctx.fillStyle = p >= 0.5
          ? `rgba(37, 99, 235, ${0.05 + strength * 0.16})`
          : `rgba(217, 119, 6, ${0.05 + strength * 0.16})`;
        ctx.fillRect(gx * cellW, gy * cellH, cellW + 0.5, cellH + 0.5);
      }
    }
    // Points.
    for (const point of points) {
      ctx.beginPath();
      ctx.arc(toPxX(point.x), toPxY(point.y), 5, 0, Math.PI * 2);
      ctx.fillStyle = point.label === 1 ? "#2563eb" : "#d97706";
      ctx.fill();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
    }
  }, [points, model]);

  return (
    <figure className="m-0 overflow-hidden rounded-[20px] border border-border bg-white shadow-card">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-5 py-3.5">
        <p className="text-[13px] font-medium text-foreground">
          Live boundary <span className="text-muted-foreground">· logistic regression fit in your browser, right now</span>
        </p>
        <p className="font-mono text-xs tabular-nums text-muted-foreground" role="status" aria-live="polite">
          accuracy <span className="font-semibold text-foreground">{(accuracy * 100).toFixed(1)}%</span> on 120 seeded points
        </p>
      </div>
      <canvas
        ref={canvasRef}
        width={720}
        height={450}
        className="block h-auto w-full"
        role="img"
        aria-label={`Decision boundary over two interleaving moon shapes. A ${quadratic ? "quadratic" : "linear"} logistic boundary is shaded; computed accuracy on the displayed points is ${(accuracy * 100).toFixed(1)} percent at noise ${noise.toFixed(2)}.`}
      />
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3 border-t border-border px-5 py-4">
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Noise σ</span><output className="font-mono tabular-nums">{noise.toFixed(2)}</output></span>
          <input aria-label="Boundary playground noise" type="range" min={0} max={0.5} step={0.05} value={noise} onChange={(event) => setNoise(Number(event.target.value))} className="mt-2 w-44 accent-[var(--data-blue)]" />
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Features</span>
          <select aria-label="Boundary playground features" value={quadratic ? "quadratic" : "linear"} onChange={(event) => setQuadratic(event.target.value === "quadratic")} className="mt-1 block rounded-full border border-border bg-background px-3.5 py-1.5 text-sm">
            <option value="linear">linear [x, y]</option>
            <option value="quadratic">quadratic [+ x², xy, y²]</option>
          </select>
        </label>
        <p className="ml-auto hidden text-xs leading-5 text-muted-foreground sm:block">
          Shading is the fitted model&apos;s P(class 1). Raise the noise<br className="hidden lg:block" /> and watch a linear boundary fail where quadratic holds.
        </p>
      </div>
    </figure>
  );
}
