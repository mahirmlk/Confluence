"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { resolveCssVarsInSvg } from "@confluence/visualization/colors";
import {
  conditionalScore,
  guidedScore,
  sampleGuided,
  summarizeGuidance,
  unconditionalScore,
} from "@confluence/generative-core/guidance-core";

const CFG_TEX = "\\tilde{s}=s_{\\mathrm{uncond}}+w\\left(s_{\\mathrm{cond}}-s_{\\mathrm{uncond}}\\right)";
const TILT_TEX = "\\tilde{p}(x)\\propto p_{\\mathrm{uncond}}(x)^{1-w}\\,p_{\\mathrm{cond}}(x)^{w}";

function ScoreCurves({ guidanceWeight, classLabel }: { guidanceWeight: number; classLabel: "A" | "B" }) {
  const [activeCurve, setActiveCurve] = useState<"unconditional" | "conditional" | "guided" | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", "560");
    clone.setAttribute("height", "180");
    const text = resolveCssVarsInSvg(new XMLSerializer().serializeToString(clone));
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "guidance-score-curves.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const width = 560;
  const height = 180;
  const margins = { left: 38, right: 12, top: 10, bottom: 24 };
  const xs = Array.from({ length: 81 }, (_, i) => -6 + (i / 80) * 13);
  const curves = [
    { role: "unconditional" as const, label: "unconditional", color: "#94a3b8", fn: (x: number) => unconditionalScore(x) },
    { role: "conditional" as const, label: `conditional ${classLabel}`, color: "#059669", fn: (x: number) => conditionalScore(x, classLabel) },
    { role: "guided" as const, label: `guided (w=${guidanceWeight.toFixed(1)})`, color: "#2563eb", fn: (x: number) => guidedScore(x, classLabel, guidanceWeight) },
  ].map((curve) => ({ ...curve, values: xs.map(curve.fn) }));
  const all = curves.flatMap((c) => c.values);
  const lo = Math.min(-1, ...all);
  const hi = Math.max(1, ...all);
  const px = (x: number) => margins.left + ((x + 6) / 13) * (width - margins.left - margins.right);
  const py = (v: number) => margins.top + (1 - (v - lo) / (hi - lo)) * (height - margins.top - margins.bottom);
  const pathFor = (values: number[]) => values.map((v, i) => `${i === 0 ? "M" : "L"} ${px(xs[i]).toFixed(1)} ${py(v).toFixed(1)}`).join(" ");
  return (
    <figure aria-labelledby="guidance-score-caption">
      <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-labelledby="guidance-score-title guidance-score-desc">
        <title id="guidance-score-title">Exact scores of the unconditional, conditional, and guided distributions</title>
        <desc id="guidance-score-desc">Score ∇log p(x) over x from −6 to 7 for the equal four-mode mixture (grey), class {classLabel} conditional (green), and the classifier-free guided combination at weight {guidanceWeight.toFixed(1)} (blue). At w=1 guided equals conditional exactly.</desc>
        <rect width={width} height={height} fill="var(--background)" />
        <line x1={margins.left} x2={width - margins.right} y1={py(0)} y2={py(0)} stroke="currentColor" strokeOpacity="0.3" strokeDasharray="4 3" />
        {curves.map((curve) => <path key={curve.label} d={pathFor(curve.values)} fill="none" stroke={curve.color} strokeWidth="2" opacity={activeCurve === null || activeCurve === curve.role ? 1 : 0.15} />)}
        <text x={margins.left} y={height - 6} fontSize="10" className="fill-muted-foreground">x = −6</text>
        <text x={width - margins.right} y={height - 6} textAnchor="end" fontSize="10" className="fill-muted-foreground">x = +7</text>
      </svg>
      <figcaption id="guidance-score-caption" className="mt-1 flex flex-wrap items-center gap-4 text-xs text-muted-foreground">
        {curves.map((curve) => (
          <button key={curve.label} type="button" aria-pressed={activeCurve === curve.role} onClick={() => setActiveCurve((current) => (current === curve.role ? null : curve.role))} className={`inline-flex items-center rounded px-1 ${activeCurve === curve.role ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: curve.color }} />{curve.label}</button>
        ))}
        <button type="button" onClick={exportFigureSvg} className="rounded border border-border px-2 py-1 hover:bg-secondary">Export figure SVG</button>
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
          <rect key={i} x={i * barWidth + 1} y={height - 18 - (count / max) * (height - 34)} width={barWidth - 2} height={(count / max) * (height - 34)} fill="var(--data-blue)" opacity="0.85" />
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
  const [prediction, setPrediction] = useState<"high" | "mid" | "low" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  useEffect(() => { setPredictionChecked(false); }, [guidanceWeight, classLabel]);
  const equationHtml = useMemo(() => ({
    cfg: katex.renderToString(CFG_TEX, { throwOnError: false }),
    tilt: katex.renderToString(TILT_TEX, { throwOnError: false }),
  }), []);
  const actualRegionBand: "high" | "mid" | "low" | null = !summary ? null
    : summary.inClassRegion >= 0.8 ? "high" : summary.inClassRegion >= 0.5 ? "mid" : "low";
  const exportPython = () => {
    if (!summary) return;
    const means = classLabel === "B" ? [2, 4] : [-2, 0];
    const lines = [
      "# Recompute guidance summary statistics from the displayed samples in plain Python.",
      "import math",
      `samples = [${samples.map((value) => value.toFixed(4)).join(", ")}]`,
      `means = [${means.join(", ")}]`,
      `in_region = sum(1 for x in samples if ${classLabel === "B" ? "0.5 < x < 5.5" : "-5.5 < x < 0.5"}) / len(samples)`,
      "near_modes = sum(1 for x in samples if any(abs(x - m) <= 1.05 for m in means)) / len(samples)",
      "mean = sum(samples) / len(samples)",
      "sd = math.sqrt(sum((x - mean) ** 2 for x in samples) / len(samples))",
      `print(f"in-region recomputed={in_region:.4f} lesson computed: {summary.inClassRegion.toFixed(4)}")`,
      `print(f"near-modes recomputed={near_modes:.4f} lesson computed: {summary.nearModes.toFixed(4)}")`,
      `print(f"mean recomputed={mean:.4f} lesson: {summary.mean.toFixed(4)}; sd recomputed={sd:.4f} lesson: {summary.sd.toFixed(4)}")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "guidance-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const run = () => {
    setSamples(sampleGuided({ guidanceWeight, classLabel, samples: 300, steps: 200, seed: 42 }));
  };

  return (
    <section aria-labelledby="guidance-title" className="mt-6 rounded-lg border border-border bg-card p-5">
      <h2 id="guidance-title" className="text-base font-semibold">Conditioning &amp; guidance · classifier-free guidance on an analytic mixture</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Two classes, each a two-mode Gaussian mixture (A at −2/0, B at +2/+4, σ=0.7); the unconditional distribution mixes all four modes equally. Scores ∇log p(x) are exact mixture formulas, and classifier-free guidance blends them as <span role="math" aria-label="classifier-free guided score" dangerouslySetInnerHTML={{ __html: equationHtml.cfg }} />: w=0 recovers the unconditional, w=1 the pure conditional, w&gt;1 a tilted density <span role="math" aria-label="tilted density" dangerouslySetInnerHTML={{ __html: equationHtml.tilt }} /> that is sharper than the conditional itself. Samples below come from seeded Langevin dynamics against the guided score — no denoising network runs here; this isolates the guidance algebra.
      </p>

      <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-labelledby="guidance-predict-title">
        <h3 id="guidance-predict-title" className="text-sm font-semibold">Predict before you sample</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          At the current guidance weight and target class, predict the share of guided samples landing in the class region: at least 80%, 50–80%, or under 50%. The check grades against the measured in-region share after sampling. Changing w or class resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="In-region share prediction">
          {([["high", "≥ 80% in region"], ["mid", "50–80%"], ["low", "< 50%"]] as const).map(([option, label]) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-secondary" : ""}`}>{label}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !summary} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && summary && actualRegionBand && (
          <p role="status" className="mt-2 text-sm">{prediction === actualRegionBand
            ? `Correct: measured in-region share is ${(summary.inClassRegion * 100).toFixed(0)}% at w=${guidanceWeight.toFixed(1)} for class ${classLabel} (SD ${summary.sd.toFixed(2)}).`
            : `Not this time: measured in-region share is ${(summary.inClassRegion * 100).toFixed(0)}% at w=${guidanceWeight.toFixed(1)}. Raise w and watch adherence climb while SD shrinks — guidance trades diversity for class fidelity.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Blend the scores</strong> — s_cfg extrapolates from unconditional toward conditional.</li>
          <li><strong className="text-foreground">2. Sample Langevin</strong> — seeded dynamics against the guided score field.</li>
          <li><strong className="text-foreground">3. Measure the trade</strong> — in-region share up, spread down, as w grows.</li>
        </ol>
      </div>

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
          <button type="button" onClick={exportPython} className="rounded-md border border-border px-3 py-2 text-xs font-medium hover:bg-secondary">Export Python</button>
          <details className="rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
            <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): integrating the blended score gives the tilted density</summary>
            <p className="mt-2">
              A score is a gradient of log-density, so blending scores integrates (up to a constant) to blending log-densities: ∇log p̃ = (1−w)∇log p_uncond + w∇log p_cond implies log p̃ = (1−w)·log p_uncond + w·log p_cond + C, i.e. p̃ ∝ p_uncond^(1−w)·p_cond^w. At w=1 the unconditional factor vanishes (pure conditional); at w=0 the conditional does. For w&gt;1 the conditional is exponentiated past its own density while the unconditional is divided out — mass where p_cond ≫ p_uncond (inside the class region) is amplified and mass where they are comparable is suppressed, which is exactly the sharpening and SD shrinkage measured above. The cost is diversity: the tilted density concentrates, so guidance strength is a fidelity–diversity dial, not a free win. Real text-to-image systems replace the discrete class conditional with a text-conditional score; the algebra integrating the blend is unchanged.
            </p>
          </details>
        </div>
      )}

      <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the guidance subsection: KaTeX CFG-blend/tilted-density formulas, in-region prediction, step strip, expandable score-integration derivation, score-curve highlighting, SVG + Python exports) · live computation uses only the current browser page. Next in this lab: sampler comparisons below (follow-up audit).</p>
    </section>
  );
}
