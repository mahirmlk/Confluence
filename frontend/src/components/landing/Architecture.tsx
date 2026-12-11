import React from "react";
import { Reveal } from "./Reveal";

const STEPS = [
  {
    n: "01",
    label: "Your data, parsed locally",
    description: "Seeded synthetic fixtures, built-in real datasets, your own CSV — hashed, mapped, and split before anything is fit. Files never leave this device to be parsed.",
    tech: "CSV · SHA-256 row IDs",
  },
  {
    n: "02",
    label: "Compute in the browser",
    description: "scikit-learn runs in a Pyodide Web Worker; neural labs train in TensorFlow.js workers. There is no server-side training and no training WebSocket to keep alive.",
    tech: "Pyodide · TensorFlow.js",
  },
  {
    n: "03",
    label: "Evidence, measured live",
    description: "Boundaries, losses, SHAP attributions, calibration, and drift are computed from the actual run and labeled with their method — unavailable metrics stay unavailable.",
    tech: "traces · metrics · attributions",
  },
  {
    n: "04",
    label: "Workspace on this device",
    description: "Projects, experiments, immutable runs with lineage, baselines, and drafts persist in IndexedDB. Export portable JSON artifacts or notebooks at any point.",
    tech: "IndexedDB · JSON envelopes",
  },
  {
    n: "05",
    label: "Evaluation with gates",
    description: "Saved artifacts adapt into versioned suites: coverage, macro metrics, failing cases, and regression gates that report insufficient-data instead of passing silently.",
    tech: "/evals · regression gates",
  },
  {
    n: "06",
    label: "Sync only when you ask",
    description: "Account sync is an explicit, separate action for metadata — the core labs work with no account, and offline once runtime assets are cached.",
    tech: "explicit opt-in sync",
  },
];

export function Architecture() {
  return (
    <section
      id="architecture"
      aria-labelledby="architecture-heading"
      className="scroll-reveal border-t border-border bg-surface"
    >
      <div className="page-shell grid gap-12 py-16 max-md:py-16 md:py-24 lg:grid-cols-[0.9fr_1.1fr] lg:gap-20">
        <div className="lg:sticky lg:top-24 lg:self-start">
          <Reveal>
            <h2 id="architecture-heading" className="section-title mt-5">
              Local by design.
            </h2>
            <p className="font-ui mt-5 max-w-md text-[1.05rem] leading-relaxed text-muted-foreground">
              Follow an experiment from configuration through real computation
              to visual evidence — documented like infrastructure, not marketing.
              The legacy server stack this replaces is retired from the compute path; what remains of it is reference material, labeled as such.
            </p>
            <p className="mt-8 font-mono text-[11px] tracking-[0.12em] text-muted-foreground">
              PYODIDE · TENSORFLOW.JS · INDEXEDDB · LOCAL-FIRST
            </p>
          </Reveal>
        </div>

        <ol className="relative border-l border-border pl-0">
          {STEPS.map((s, i) => (
            <Reveal key={s.n} delay={Math.min(i * 60, 240)}>
              <li
                className={`relative grid grid-cols-[52px_1fr] gap-4 pl-8 ${
                  i === 0 ? "pt-0 pb-6" : i === STEPS.length - 1 ? "pt-6 pb-0" : "py-6"
                }`}
              >
                <span
                  aria-hidden="true"
                  className={`absolute left-[-5px] h-2 w-2 rounded-full border border-foreground bg-white ${
                    i === 0 ? "top-2" : "top-8"
                  }`}
                />
                <span className="font-mono pt-0.5 text-[13px] tabular-nums text-muted-foreground">
                  {s.n}
                </span>
                <div className="rounded-2xl border border-border bg-white p-5 shadow-hairline transition-[border-color,box-shadow] duration-150 hover:border-foreground/30 hover:shadow-card md:p-6">
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <h3 className="font-ui text-[1.1rem] font-semibold tracking-[-0.01em] text-foreground">
                      {s.label}
                    </h3>
                    <p className="font-mono text-[11px] tracking-[0.08em] text-muted-foreground">
                      {s.tech}
                    </p>
                  </div>
                  <p className="font-ui mt-2 text-[0.95rem] leading-relaxed text-muted-foreground">
                    {s.description}
                  </p>
                </div>
              </li>
            </Reveal>
          ))}
        </ol>
      </div>
    </section>
  );
}
