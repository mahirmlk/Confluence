"use client";

import { useMemo, useState } from "react";
import {
  conditionalScore,
  guidedScore,
  sampleGuided,
  summarizeGuidance,
  unconditionalScore,
} from "@/lib/generative/guidance-core.mjs";

function ScoreCurves({ guidanceWeight, classLabel }: { guidanceWeight: number; classLabel: "A" | "B" }) {
  const width = 560;
  const height = 180;
  const margins = { left: 38, right: 12, top: 10, bottom: 24 };
  const xs = Array.from({ length: 81 }, (_, i) => -6 + (i / 80) * 13);
  const curves = [
    { label: "unconditional", color: "#94a3b8", fn: (x: number) => unconditionalScore(x) },
    { label: `conditional ${classLabel}`, color: "#059669", fn: (x: number) => conditionalScore(x, classLabel) },
    { label: `guided (w=${guidanceWeight.toFixed(1)})`, color: "#2563eb", fn: (x: number) => guidedScore(x, classLabel, guidanceWeight) },
  ].map((curve) => ({ ...curve, values: xs.map(curve.fn) }));
  const all = curves.flatMap((c) => c.values);
  const lo = Math.min(-1, ...all);
  const hi = Math.max(1, ...all);
  const px = (x: number) => margins.left + ((x + 6) / 13) * (width - margins.left - margins.right);
  const py = (v: number) => margins.top + (1 - (v - lo) / (hi - lo)) * (height - margins.top - margins.bottom);
  const pathFor = (values: number[]) => values.map((v, i) => `${i === 0 ? "M" : "L"} ${px(xs[i]).toFixed(1)} ${py(v).toFixed(1)}`).join(" ");
  return (
    <figure aria-labelledby="guidance-score-caption">
      <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-labelledby="guidance-score-title guidance-score-desc">
        <title id="guidance-score-title">Exact scores of the unconditional, conditional, and guided distributions</title>
        <desc id="guidance-score-desc">Score ∇log p(x) over x from −6 to 7 for the equal four-mode mixture (grey), class {classLabel} conditional (green), and the classifier-free guided combination at weight {guidanceWeight.toFixed(1)} (blue). At w=1 guided equals conditional exactly.</desc>
        <rect width={width} height={height} fill="var(--background)" />
        <line x1={margins.left} x2={width - margins.right} y1={py(0)} y2={py(0)} stroke="currentColor" strokeOpacity="0.3" strokeDasharray="4 3" />
        {curves.map((curve) => <path key={curve.label} d={pathFor(curve.values)} fill="none" stroke={curve.color} strokeWidth="2" />)}
        <text x={margins.left} y={height - 6} fontSize="10" className="fill-muted-foreground">x = −6</text>
        <text x={width - margins.right} y={height - 6} textAnchor="end" fontSize="10" className="fill-muted-foreground">x = +7</text>
      </svg>
      <figcaption id="guidance-score-caption" className="mt-1 flex flex-wrap gap-4 text-xs text-muted-foreground">
        {curves.map((curve) => (
          <span key={curve.label}><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: curve.color }} />{curve.label}</span>
        ))}
      </figcaption>
    </figure>
  );
}

function Histogram({ samples }: { samples: number[] }) {
  const bins = Array.from({ length: 26 }, () => 0);
  for (const x of samples) {
    const index = Math.floor(((Math.max(-6.5, Math.min(6.5, x)) + 6.5) / 13) * 26);
    bins[Math.min(25, index)] += 1;
  }
  const max = Math.max(...bins, 1);
  const width = 560;
  const height = 150;
  const barWidth = width / 26;
  return (
    <figure aria-label="Histogram of guided samples">
      <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-label={`Histogram of ${samples.length} guided samples; tallest bin holds ${max} samples`}>
        <rect width={width} height={height} fill="var(--background)" />
        {bins.map((count, i) => (
          <rect key={i} x={i * barWidth + 1} y={height - 18 - (count / max) * (height - 34)} width={barWidth - 2} height={(count / max) * (height - 34)} fill="#2563eb" opacity="0.85" />
        ))}
        <text x={4} y={height - 4} fontSize="10" className="fill-muted-foreground">−6.5</text>
        <text x={width - 4} y={height - 4} textAnchor="end" fontSize="10" className="fill-muted-foreground">+6.5</text>
      </svg>
    </figure>
  );
}

export function GuidanceSection() {
  const [guidanceWeight, setGuidanceWeight] = useState(2);
  const [classLabel, setClassLabel] = useState<"A" | "B">("B");
  const [samples, setSamples] = useState<number[]>([]);
  const summary = useMemo(() => (samples.length ? summarizeGuidance(samples, classLabel) : null), [samples, classLabel]);

  const run = () => {
    setSamples(sampleGuided({ guidanceWeight, classLabel, samples: 300, steps: 200, seed: 42 }));
  };

  return (
    <section aria-labelledby="guidance-title" className="mt-6 rounded-lg border border-border bg-card p-5">
      <h2 id="guidance-title" className="text-base font-semibold">Conditioning &amp; guidance · classifier-free guidance on an analytic mixture</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Two classes, each a two-mode Gaussian mixture (A at −2/0, B at +2/+4, σ=0.7); the unconditional distribution mixes all four modes equally. Scores ∇log p(x) are exact mixture formulas, and classifier-free guidance blends them as s<sub>cfg</sub> = s<sub>uncond</sub> + w·(s<sub>cond</sub> − s<sub>uncond</sub>): w=0 recovers the unconditional, w=1 the pure conditional, w&gt;1 a tilted density ∝ p<sub>uncond</sub><sup>1−w</sup>·p<sub>cond</sub><sup>w</sup> that is sharper than the conditional itself. Samples below come from seeded Langevin dynamics against the guided score — no denoising network runs here; this isolates the guidance algebra.
      </p>

      <div className="mt-4 flex flex-wrap items-end gap-4">
        <label className="text-sm">
          <span className="text-muted-foreground">Target class</span>
          <select aria-label="Guidance target class" value={classLabel} onChange={(event) => { setClassLabel(event.target.value as "A" | "B"); setSamples([]); }} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            <option value="A">A (modes −2, 0)</option>
            <option value="B">B (modes +2, +4)</option>
          </select>
        </label>
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Guidance weight w</span><output className="font-mono">{guidanceWeight.toFixed(1)}</output></span>
          <input aria-label="Guidance weight" type="range" min={0} max={6} step={0.5} value={guidanceWeight} onChange={(event) => setGuidanceWeight(Number(event.target.value))} className="mt-2 w-48 accent-blue-600" />
        </label>
        <button type="button" onClick={run} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background">
          Sample guided Langevin (300)
        </button>
      </div>

      <div className="mt-4">
        <ScoreCurves guidanceWeight={guidanceWeight} classLabel={classLabel} />
      </div>

      {samples.length > 0 && summary && (
        <div className="mt-4 space-y-3">
          <Histogram samples={samples} />
          <dl className="grid gap-2 text-sm sm:grid-cols-4" role="status">
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">In class-{classLabel} region</dt><dd className="mt-1 font-mono text-base">{(summary.inClassRegion * 100).toFixed(0)}%</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Near modes (±1.05)</dt><dd className="mt-1 font-mono text-base">{(summary.nearModes * 100).toFixed(0)}%</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Mean</dt><dd className="mt-1 font-mono text-base">{summary.mean.toFixed(2)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">SD (tilt shrinks it)</dt><dd className="mt-1 font-mono text-base">{summary.sd.toFixed(2)}</dd></div>
          </dl>
          <p className="text-xs text-muted-foreground">
            At w=0 expect ≈{classLabel === "B" ? "46%" : "54%"} in-region mass (the unconditional half of the mixture, up to Langevin/seed variation); w=1 lands on the conditional; w&gt;1 concentrates further (sd drops) — guidance trades diversity for class adherence, measured here rather than asserted. Text conditioning in real diffusion models replaces the class label with a text embedding; the algebra is the same.
          </p>
        </div>
      )}
    </section>
  );
}
