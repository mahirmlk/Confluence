import React from "react";
import { Reveal } from "./Reveal";

const FEATURES = [
  {
    n: "01",
    title: "Computation you can audit",
    description:
      "Models train in Web Workers on this device — Pyodide for scikit-learn, TensorFlow.js for neural labs. Every chart traces to a run you can replay, compare, and export.",
  },
  {
    n: "02",
    title: "Real data, honestly labeled",
    description:
      "Built-in datasets ship with rows, features, task, and target visible. Seeded synthetic fixtures are labeled synthetic; mapped CSVs keep stable row IDs and hashes.",
  },
  {
    n: "03",
    title: "First-principles learning",
    description:
      "Foundations labs connect the math to the machine: spans, SVD, chain rule, Bayes, sampling — each ending in the lab or paper where it earns its keep.",
  },
  {
    n: "04",
    title: "Evidence, not leaderboards",
    description:
      "Model Autopsy, exact SHAP attributions, calibration and drift diagnostics, and an Evaluation Studio where missing metrics stay missing — never silently zero.",
  },
  {
    n: "05",
    title: "Matched-condition comparison",
    description:
      "Race optimizers, algorithms, and configurations on identical data, splits, and budgets — with the conditions printed next to the result.",
  },
  {
    n: "06",
    title: "A workspace that remembers",
    description:
      "Runs, experiments, baselines, and lineage persist locally in IndexedDB at /workspace — browsable, comparable, and exportable as portable JSON.",
  },
];

/** Deterministic gradient-descent loss series on a quadratic bowl (computed, not drawn). */
const LOSS_SERIES: number[] = (() => {
  let w = 2.4;
  const series: number[] = [];
  for (let i = 0; i < 48; i += 1) {
    series.push(w * w);
    w -= 0.08 * 2 * w;
  }
  return series;
})();

function LossCurveVisual() {
  const width = 480;
  const height = 260;
  const padding = 28;
  const max = Math.max(...LOSS_SERIES);
  const px = (i: number) => padding + (i / (LOSS_SERIES.length - 1)) * (width - padding * 2);
  const py = (v: number) => height - padding - (v / max) * (height - padding * 2);
  const path = LOSS_SERIES.map((v, i) => `${i === 0 ? "M" : "L"} ${px(i).toFixed(1)} ${py(v).toFixed(1)}`).join(" ");
  const last = LOSS_SERIES.at(-1) ?? 0;
  return (
    <figure className="m-0 rounded-[20px] border border-border bg-white p-5 shadow-card md:p-6">
      <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-label={`Gradient descent loss curve computed live: loss falls from ${LOSS_SERIES[0].toFixed(2)} to ${last.toFixed(4)} over 48 steps on a quadratic bowl`}>
        <rect width={width} height={height} fill="var(--background)" />
        {[0.25, 0.5, 0.75, 1].map((f) => (
          <line key={f} x1={padding} x2={width - padding} y1={py(max * f)} y2={py(max * f)} stroke="var(--border)" strokeWidth="1" />
        ))}
        <path d={path} fill="none" stroke="var(--data-blue)" strokeWidth="2.5" strokeLinecap="round" />
        <circle cx={px(0)} cy={py(LOSS_SERIES[0])} r="4" fill="var(--data-blue)" />
        <circle cx={px(LOSS_SERIES.length - 1)} cy={py(last)} r="4" fill="var(--data-blue)" />
        <text x={padding} y={height - 8} fontSize="11" className="font-mono fill-muted-foreground">step 0 · {(LOSS_SERIES[0]).toFixed(2)}</text>
        <text x={width - padding} y={height - 8} textAnchor="end" fontSize="11" className="font-mono fill-muted-foreground">step 47 · {last.toFixed(4)}</text>
      </svg>
      <figcaption className="mt-3 text-sm leading-6 text-muted-foreground">
        This curve is computed on every render — gradient descent on f(w)=w² from w=2.4, learning rate 0.08. The labs below run the same loop on real models, with the same honesty about what converged and what did not.
      </figcaption>
    </figure>
  );
}

export function Features() {
  return (
    <section id="features" aria-labelledby="features-heading" className="scroll-reveal border-t border-border bg-white">
      <div className="page-shell py-16 max-md:py-16 md:py-24">
        <Reveal>
          <h2 id="features-heading" className="section-title mt-5 max-w-3xl">
            Built for understanding.
          </h2>
          <p className="font-ui mt-5 max-w-2xl text-[1.05rem] leading-relaxed text-muted-foreground">
            Not another toy demo. Confluence runs real algorithms with real
            computation, wrapped in an interface designed for exploration.
          </p>
        </Reveal>

        <div className="mt-12 grid gap-12 md:mt-16 lg:grid-cols-[1.15fr_0.85fr] lg:gap-16">
          <div>
            {FEATURES.map((f, i) => (
              <Reveal key={f.n} delay={Math.min(i * 60, 240)}>
                <div
                  className={`group grid gap-2 border-t border-border py-7 transition-colors duration-150 hover:bg-surface md:grid-cols-[72px_1fr] md:gap-8 md:py-8 ${
                    i === FEATURES.length - 1 ? "border-b" : ""
                  }`}
                >
                  <p className="font-mono pt-0.5 text-[13px] tabular-nums text-muted-foreground transition-colors group-hover:text-foreground md:pt-1">
                    {f.n}
                  </p>
                  <div>
                    <h3 className="font-ui text-[1.3rem] font-semibold tracking-[-0.02em] text-foreground">
                      {f.title}
                    </h3>
                    <p className="font-ui mt-2 max-w-2xl leading-relaxed text-muted-foreground">
                      {f.description}
                    </p>
                  </div>
                </div>
              </Reveal>
            ))}
          </div>

          <div className="lg:sticky lg:top-24 lg:self-start">
            <Reveal delay={120}>
              <LossCurveVisual />
              <p className="mt-4 text-sm text-muted-foreground">Data → model → behavior, computed — never illustrated.</p>
            </Reveal>
          </div>
        </div>
      </div>
    </section>
  );
}
