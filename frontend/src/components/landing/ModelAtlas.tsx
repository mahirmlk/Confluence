"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import styles from "./HomepageChapters.module.css";

type Method = "logistic" | "neighbors" | "tree";
type Point = { x: number; y: number; label: 0 | 1 };

const POINTS: Point[] = Array.from({ length: 25 }, (_, index) => {
  const angle = (index / 24) * Math.PI;
  return [
    { x: (Math.cos(angle) + 1.4) / 3.6, y: (1.6 - Math.sin(angle)) / 3, label: 0 as const },
    { x: (Math.cos(Math.PI + angle) + 2.2) / 3.6, y: (1.1 + Math.sin(angle)) / 3, label: 1 as const },
  ];
}).flat();

const METHODS: { value: Method; label: string }[] = [
  { value: "logistic", label: "Logistic regression" },
  { value: "neighbors", label: "Nearest neighbors" },
  { value: "tree", label: "Decision stump" },
];

function fitLogistic() {
  const weights = [0, 0, 0];
  for (let step = 0; step < 600; step += 1) {
    const gradient = [0, 0, 0];
    for (const point of POINTS) {
      const probability = 1 / (1 + Math.exp(-(weights[0] + weights[1] * point.x + weights[2] * point.y)));
      const error = probability - point.label;
      gradient[0] += error;
      gradient[1] += error * point.x;
      gradient[2] += error * point.y;
    }
    weights.forEach((weight, index) => { weights[index] = weight - (gradient[index] / POINTS.length) * 1.5; });
  }
  return (x: number, y: number) => 1 / (1 + Math.exp(-(weights[0] + weights[1] * x + weights[2] * y)));
}

function fitStump() {
  let best = { axis: "x" as "x" | "y", threshold: 0.5, above: 1 as 0 | 1, correct: -1 };
  for (const axis of ["x", "y"] as const) {
    for (let step = 1; step < 20; step += 1) {
      const threshold = step / 20;
      for (const above of [0, 1] as const) {
        const correct = POINTS.filter((point) => ((point[axis] > threshold ? above : 1 - above) === point.label)).length;
        if (correct > best.correct) best = { axis, threshold, above, correct };
      }
    }
  }
  return (x: number, y: number) => ((best.axis === "x" ? x : y) > best.threshold ? best.above : 1 - best.above);
}

const logistic = fitLogistic();
const stump = fitStump();
const predictors: Record<Method, (x: number, y: number) => number> = {
  logistic,
  tree: stump,
  neighbors: (x, y) => {
    const nearest = [...POINTS].sort((a, b) => ((a.x - x) ** 2 + (a.y - y) ** 2) - ((b.x - x) ** 2 + (b.y - y) ** 2)).slice(0, 5);
    return nearest.filter((point) => point.label === 1).length / nearest.length;
  },
};

function AtlasCanvas({ method }: { method: Method }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;
    const cell = 10;
    for (let y = 0; y < canvas.height; y += cell) {
      for (let x = 0; x < canvas.width; x += cell) {
        const probability = predictors[method]((x + cell / 2) / canvas.width, (y + cell / 2) / canvas.height);
        context.fillStyle = probability >= 0.5 ? "#d4e0e0" : "#efc5b6";
        context.fillRect(x, y, cell + 0.5, cell + 0.5);
      }
    }
    for (const point of POINTS) {
      context.beginPath();
      context.arc(point.x * canvas.width, point.y * canvas.height, 5.5, 0, Math.PI * 2);
      context.fillStyle = point.label === 1 ? "#294d5a" : "#b4513b";
      context.fill();
      context.lineWidth = 2;
      context.strokeStyle = "#fff9ef";
      context.stroke();
    }
  }, [method]);
  return <canvas ref={ref} width={600} height={380} className={styles.atlasCanvas} aria-hidden="true" />;
}

export function ModelAtlas() {
  const [left, setLeft] = useState<Method>("logistic");
  const [right, setRight] = useState<Method>("neighbors");
  const [split, setSplit] = useState(50);
  return (
    <section id="model-atlas" className={`${styles.section} ${styles.atlas}`} aria-labelledby="atlas-heading">
      <div className={styles.shell}>
        <div className={styles.atlasGrid}>
          <div className={styles.sectionCopy}>
            <p className={styles.kicker}>THE MODEL ATLAS</p>
            <h2 id="atlas-heading">Same data.<br /><em>Different lines.</em></h2>
            <p>Keep the points in place. Change the model and watch where its decision line moves.</p>
            <div className={styles.atlasIndex} aria-label="Model families">
              <span>Classification <i>on the table</i></span>
              <Link href="/algorithms">Regression ↗</Link>
              <Link href="/algorithms">Clustering ↗</Link>
              <Link href="/algorithms">Dimensionality reduction ↗</Link>
            </div>
            <Link className={styles.textLink} href="/app?view=compare">Compare models <span aria-hidden="true">↗</span></Link>
          </div>
          <div className={styles.atlasObject}>
            <span className={styles.atlasTape} aria-hidden="true" />
            <div className={styles.atlasPaper}>
              <div className={styles.atlasPaperHead}>
                <span>FIXED SAMPLE / BINARY CLASSIFICATION</span>
                <span>DRAG TO COMPARE</span>
              </div>
              <div className={styles.atlasPlot}>
                <AtlasCanvas method={left} />
                <div className={styles.atlasOverlay} style={{ clipPath: `inset(0 0 0 ${split}%)` }}><AtlasCanvas method={right} /></div>
                <span className={styles.atlasDivider} style={{ left: `${split}%` }} aria-hidden="true"><span>↔</span></span>
                <input className={styles.atlasRange} aria-label="Drag the divider to compare model predictions" type="range" min="0" max="100" value={split} onChange={(event) => setSplit(Number(event.target.value))} />
              </div>
              <div className={styles.atlasControls}>
                <label>Left sheet<select value={left} onChange={(event) => setLeft(event.target.value as Method)}>{METHODS.map((method) => <option key={method.value} value={method.value}>{method.label}</option>)}</select></label>
                <label>Right sheet<select value={right} onChange={(event) => setRight(event.target.value as Method)}>{METHODS.map((method) => <option key={method.value} value={method.value}>{method.label}</option>)}</select></label>
              </div>
              <p className={styles.atlasCaption}>Both boundaries are fitted or calculated here from the same sample points. The shaded field shows each model&apos;s class prediction.</p>
            </div>
            <span className={styles.atlasScribble} aria-hidden="true">same points, different decisions ↗</span>
          </div>
        </div>
      </div>
    </section>
  );
}
