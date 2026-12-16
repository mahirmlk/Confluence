import React from "react";
import Link from "next/link";
import { Reveal } from "./Reveal";

const DATASETS = [
  {
    name: "Breast Cancer",
    rows: "569 rows",
    features: "30 features",
    task: "Classification",
    target: "diagnosis",
  },
  {
    name: "Digits",
    rows: "1,797 rows",
    features: "64 features",
    task: "Classification",
    target: "digit",
  },
  {
    name: "Titanic",
    rows: "1,309 rows",
    features: "6 features",
    task: "Classification",
    target: "survived",
  },
  {
    name: "Heart Disease",
    rows: "1,025 rows",
    features: "7 features",
    task: "Classification",
    target: "target",
  },
  {
    name: "Penguins",
    rows: "342 rows",
    features: "2 features",
    task: "Classification",
    target: "species",
  },
  {
    name: "Iris",
    rows: "150 rows",
    features: "4 features",
    task: "Classification",
    target: "species",
  },
];

function DatasetScatter() {
  // Deterministic pseudo-scatter (seeded LCG) — same points on every render.
  let state = 42;
  const next = () => {
    state = (state * 1103515245 + 12345) % 2147483648;
    return state / 2147483648;
  };
  const clusters = [
    { cx: 90, cy: 70, spread: 26 },
    { cx: 230, cy: 110, spread: 34 },
    { cx: 150, cy: 190, spread: 22 },
  ];
  const points = clusters.flatMap((cluster, ci) =>
    Array.from({ length: 34 }, () => ({
      x: cluster.cx + (next() - 0.5) * 2 * cluster.spread,
      y: cluster.cy + (next() - 0.5) * 2 * cluster.spread,
      cluster: ci,
    })),
  );
  const colors = ["var(--data-blue)", "var(--data-amber)", "var(--data-green)"];
  return (
    <svg viewBox="0 0 320 240" className="h-auto w-full" role="img" aria-label="Seeded scatter plot with three overlapping clusters">
      <rect width="320" height="240" fill="var(--background)" />
      {points.map((point, i) => (
        <circle key={i} cx={point.x} cy={point.y} r="3" fill={colors[point.cluster]} opacity="0.75" />
      ))}
      <circle cx="292" cy="36" r="3.5" fill="var(--data-red)" />
      <text x="282" y="28" fontSize="10" className="fill-muted-foreground">outlier</text>
    </svg>
  );
}

export function Datasets() {
  return (
    <section
      id="datasets"
      aria-labelledby="datasets-heading"
      className="border-t border-border bg-surface"
    >
      <div className="page-shell grid gap-12 py-16 max-md:py-16 md:py-24 lg:grid-cols-[0.9fr_1.1fr] lg:gap-20">
        <div className="lg:sticky lg:top-24 lg:self-start">
          <Reveal>
            <p className="mono-label">Datasets</p>
            <h2 id="datasets-heading" className="section-title mt-5">
              Real data.
              <br />
              Real behavior.
            </h2>
            <p className="font-ui mt-5 max-w-md text-[1.05rem] leading-relaxed text-muted-foreground">
              Every dataset ships with its full shape — rows, features, task,
              and target — so you know exactly what the model is learning from.
            </p>
            <Link
              href="/app"
              className="font-ui group mt-8 inline-flex items-center gap-2 text-[0.95rem] font-medium text-foreground"
            >
              Explore datasets in the visualizer
              <span aria-hidden="true" className="row-arrow">
                →
              </span>
            </Link>
            <figure className="m-0 mt-10 rounded-[20px] border border-border bg-white p-5 shadow-card">
              <DatasetScatter />
              <figcaption className="mt-3 text-sm leading-6 text-muted-foreground">
                A seeded scatter of the kind of data the labs fit — clusters, overlap, and the occasional outlier are the lesson, not decoration. Counts come from the datasets listed here, never from a stock illustration.
              </figcaption>
            </figure>
          </Reveal>
        </div>

        <div>
          <ul>
            {DATASETS.map((d, i) => (
              <Reveal key={d.name} delay={Math.min(i * 60, 240)}>
                <li
                  className={`border-t border-border py-5 transition-colors duration-150 hover:bg-white ${
                    i === DATASETS.length - 1 ? "border-b" : ""
                  }`}
                >
                  <div className="flex items-baseline justify-between gap-4 max-md:flex-col max-md:items-start max-md:gap-1">
                    <h3 className="font-ui text-[1.15rem] font-semibold tracking-[-0.01em] text-foreground">
                      {d.name}
                    </h3>
                    <p className="font-mono shrink-0 text-[11px] tracking-[0.1em] text-muted-foreground uppercase">
                      {d.task}
                    </p>
                  </div>
                  <p className="font-mono mt-2 text-xs tracking-[0.06em] text-muted-foreground uppercase">
                    {d.rows} · {d.features} · target: {d.target}
                  </p>
                </li>
              </Reveal>
            ))}
          </ul>
          <Reveal>
            <p className="font-mono mt-6 text-[11px] tracking-[0.1em] text-muted-foreground uppercase">
              + 19 more in the visualizer
            </p>
          </Reveal>
        </div>
      </div>
    </section>
  );
}
