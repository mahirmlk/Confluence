"use client";

import { useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import {
  runSamplerComparison,
  type SamplerKind,
} from "@confluence/generative-core/sampler-core";

const SAMPLERS: Array<{ id: SamplerKind; label: string; color: string }> = [
  { id: "ddim-eta0", label: "DDIM η=0 (deterministic)", color: "#2563eb" },
  { id: "ddim-eta0.5", label: "DDIM η=0.5", color: "#7c3aed" },
  { id: "ddim-eta1", label: "DDIM η=1 (DDPM-like noise)", color: "#d97706" },
  { id: "ancestral", label: "Ancestral subsequence (exact posterior)", color: "#059669" },
];

const NFE_GRID = [2, 4, 8, 16, 32, 64];
const W1_TEX = "\\mathrm{W}_1=\\int\\left|F_{\\mathrm{emp}}(x)-F(x)\\right|dx";
const DDIM_TEX = "x_{t'}=\\sqrt{\\bar{\\alpha}_{t'}}\\,\\hat{x}_0+\\sqrt{1-\\bar{\\alpha}_{t'}-\\sigma^2}\\,\\hat{\\varepsilon}+\\sigma z";

interface RowResult {
  sampler: SamplerKind;
  nfe: number;
  wasserstein: number;
  sd: number;
  modeMassError: number;
}

function W1Chart({ rows }: { rows: RowResult[] }) {
  const [activeSampler, setActiveSampler] = useState<SamplerKind | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", "560");
    clone.setAttribute("height", "200");
    const text = new XMLSerializer().serializeToString(clone);
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "sampler-w1-chart.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const width = 560;
  const height = 200;
  const margins = { left: 46, right: 14, top: 12, bottom: 28 };
  const maxW = Math.max(0.5, ...rows.map((r) => r.wasserstein));
  const px = (nfe: number) => margins.left + (Math.log2(nfe) / Math.log2(64)) * (width - margins.left - margins.right);
  const py = (w: number) => margins.top + (1 - w / maxW) * (height - margins.top - margins.bottom);
  return (
    <figure aria-labelledby="sampler-chart-caption">
      <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-labelledby="sampler-chart-title sampler-chart-desc">
        <title id="sampler-chart-title">Wasserstein distance to the target mixture versus sampler evaluations</title>
        <desc id="sampler-chart-desc">Each line is one sampler family across NFE budgets 2 to 64 on a log₂ axis. DDIM variants improve with NFE; the exact-posterior ancestral subsequence is flat because its distribution is exact at any subsequence (remaining error is Monte Carlo noise at 300 samples).</desc>
        <rect width={width} height={height} fill="var(--background)" />
        {[0, 0.25, 0.5].map((tick) => (
          <g key={tick}>
            <line x1={margins.left} x2={width - margins.right} y1={py(tick)} y2={py(tick)} stroke="currentColor" strokeOpacity="0.12" />
            <text x={margins.left - 6} y={py(tick) + 3} textAnchor="end" fontSize="10" className="fill-muted-foreground">{tick.toFixed(2)}</text>
          </g>
        ))}
        {NFE_GRID.map((nfe) => (
          <text key={nfe} x={px(nfe)} y={height - 8} textAnchor="middle" fontSize="10" className="fill-muted-foreground">{nfe}</text>
        ))}
        {SAMPLERS.map((sampler) => {
          const points = rows.filter((r) => r.sampler === sampler.id).sort((a, b) => a.nfe - b.nfe);
          if (points.length < 2) return null;
          const path = points.map((p, i) => `${i === 0 ? "M" : "L"} ${px(p.nfe).toFixed(1)} ${py(p.wasserstein).toFixed(1)}`).join(" ");
          return <path key={sampler.id} d={path} fill="none" stroke={sampler.color} strokeWidth="2" opacity={activeSampler === null || activeSampler === sampler.id ? 1 : 0.15} />;
        })}
      </svg>
      <figcaption id="sampler-chart-caption" className="mt-1 flex flex-wrap items-center gap-4 text-xs text-muted-foreground">
        {SAMPLERS.map((sampler) => (
          <button key={sampler.id} type="button" aria-pressed={activeSampler === sampler.id} onClick={() => setActiveSampler((current) => (current === sampler.id ? null : sampler.id))} className={`inline-flex items-center rounded px-1 ${activeSampler === sampler.id ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: sampler.color }} />{sampler.label}</button>
        ))}
        <span>x: NFE (log₂ scale) · y: W₁ to analytic target</span>
        <button type="button" onClick={exportFigureSvg} className="rounded border border-border px-2 py-1 hover:bg-secondary">Export figure SVG</button>
      </figcaption>
    </figure>
  );
}

export function SamplerSection() {
  const [rows, setRows] = useState<RowResult[]>([]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  const [prediction, setPrediction] = useState<SamplerKind | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const equationHtml = useMemo(() => ({
    w1: katex.renderToString(W1_TEX, { throwOnError: false }),
    ddim: katex.renderToString(DDIM_TEX, { throwOnError: false }),
  }), []);
  const atNfe2 = rows.filter((row) => row.nfe === 2);
  const actualBestAt2: SamplerKind | null = atNfe2.length === SAMPLERS.length
    ? atNfe2.reduce((best, row) => (row.wasserstein < best.wasserstein ? row : best), atNfe2[0]).sampler
    : null;
  const exportPython = () => {
    if (rows.length < SAMPLERS.length * NFE_GRID.length) return;
    const fmt = (value: number) => value.toFixed(4);
    const lines = [
      "# Verify the sampler-comparison claims from the displayed rows in plain Python.",
      `rows = [${rows.map((row) => `("${row.sampler}", ${row.nfe}, ${fmt(row.wasserstein)}, ${fmt(row.sd)}, ${fmt(row.modeMassError)})`).join(", ")}]`,
      "def series(sampler):",
      "    return sorted((nfe, w) for s, nfe, w, _, _ in rows if s == sampler)",
      "ancestral = [w for _, w in series('ancestral')]",
      "ddim0 = [w for _, w in series('ddim-eta0')]",
      "print(f\"ancestral W1 range={max(ancestral) - min(ancestral):.4f} (flat: exact at any NFE)\")",
      "print(f\"ddim eta0 W1 {ddim0[0]:.4f} -> {ddim0[-1]:.4f} over NFE (discretization error falls)\")",
      "at2 = {s: w for s, nfe, w, _, _ in rows if nfe == 2}",
      "print(f\"best at NFE=2: {min(at2, key=at2.get)}\")",
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "sampler-comparison-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const runAll = async () => {
    if (running) return;
    setRunning(true);
    setError("");
    setRows([]);
    setPredictionChecked(false);
    try {
      const collected: RowResult[] = [];
      for (const sampler of SAMPLERS) {
        for (const nfe of NFE_GRID) {
          await new Promise((resolve) => setTimeout(resolve, 0));
          const result = runSamplerComparison({ sampler: sampler.id, nfe, samples: 300, seed: 1000 });
          collected.push({
            sampler: sampler.id,
            nfe,
            wasserstein: result.wasserstein,
            sd: result.sd,
            modeMassError: result.modeMassError,
          });
          setRows([...collected]);
        }
      }
    } catch (runError) {
      setError(runError instanceof Error ? runError.message : "Sampler comparison failed.");
    } finally {
      setRunning(false);
    }
  };

  return (
    <section aria-labelledby="sampler-title" className="mt-6 rounded-lg border border-border bg-card p-5">
      <h2 id="sampler-title" className="text-base font-semibold">Sampler comparison · quality versus NFE on the analytic mixture</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        All samplers start from the exact terminal marginal of this lab&apos;s three-mode mixture and use <strong className="text-foreground">oracle</strong> posteriors (exact x̂₀ / exact component conditionals) — a learned ε-network would add its own approximation error on top of everything below. That isolation is the point: DDIM&apos;s error here is pure time-discretization (worse at NFE 2, converging by NFE 16–64), while ancestral subsequence sampling with exact posteriors is distributionally exact at any NFE, leaving only Monte Carlo error at 300 samples. Quality is the 1-D Wasserstein distance <span role="math" aria-label="Wasserstein distance" dangerouslySetInnerHTML={{ __html: equationHtml.w1 }} /> to the analytic target CDF, plus mode-mass deviation. In learned models the ancestral chain cannot skip steps this way — its reverse kernels are only trained for neighboring timesteps — which is why DDIM exists.
      </p>
      <p className="mt-2 overflow-x-auto text-sm leading-7">DDIM jumps a subsequence with <span role="math" aria-label="DDIM update" dangerouslySetInnerHTML={{ __html: equationHtml.ddim }} />, where σ settles the η=0 deterministic ↔ η=1 DDPM-like noise dial.</p>

      <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-labelledby="sampler-predict-title">
        <h3 id="sampler-predict-title" className="text-sm font-semibold">Predict before you sweep</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          At the tightest budget (NFE = 2, two evaluations), which sampler achieves the lowest W₁ distance to the target? The check grades against the measured NFE=2 rows. Starting a new sweep resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Best sampler at NFE 2 prediction">
          {SAMPLERS.map((sampler) => (
            <button key={sampler.id} type="button" aria-pressed={prediction === sampler.id} onClick={() => { setPrediction(sampler.id); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === sampler.id ? "bg-secondary" : ""}`}>{sampler.label}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !actualBestAt2} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && actualBestAt2 && (
          <p role="status" className="mt-2 text-sm">{prediction === actualBestAt2
            ? `Correct: at NFE=2 the lowest W₁ is ${SAMPLERS.find((s) => s.id === actualBestAt2)?.label} (${atNfe2.find((r) => r.sampler === actualBestAt2)?.wasserstein.toFixed(3)}).`
            : `Not this time: at NFE=2 the lowest W₁ is ${SAMPLERS.find((s) => s.id === actualBestAt2)?.label}. With exact posteriors the ancestral subsequence is exact at any budget; DDIM pays discretization error that only vanishes as NFE grows.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Fix oracle posteriors</strong> — exact x̂₀ removes learned-model error from the comparison.</li>
          <li><strong className="text-foreground">2. Sweep NFE 2→64</strong> — DDIM discretization falls; ancestral stays flat.</li>
          <li><strong className="text-foreground">3. Read W₁ honestly</strong> — remaining ancestral error is Monte Carlo noise at 300 samples.</li>
        </ol>
      </div>
      <button type="button" onClick={() => void runAll()} disabled={running} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">
        {running ? "Running comparison…" : "Run sampler × NFE comparison (300 samples each)"}
      </button>{" "}
      <button type="button" onClick={exportPython} disabled={rows.length < SAMPLERS.length * NFE_GRID.length} className="mt-3 rounded-lg border border-border px-4 py-2 text-sm font-medium hover:bg-secondary disabled:cursor-not-allowed disabled:opacity-40">
        Export Python
      </button>
      {error && <p className="mt-2 rounded border border-destructive/40 px-3 py-2 text-sm text-destructive" role="alert">{error}</p>}

      {rows.length >= 2 && (
        <div className="mt-4 space-y-4">
          <W1Chart rows={rows} />
          <div className="overflow-x-auto rounded-lg border border-border">
            <table className="w-full min-w-[560px] text-left text-sm">
              <caption className="sr-only">Sampler quality by NFE: Wasserstein distance, sample SD, and mode-mass error</caption>
              <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground">
                <tr><th className="px-3 py-2">Sampler</th><th className="px-3 py-2">NFE</th><th className="px-3 py-2">W₁ ↓</th><th className="px-3 py-2">Sample SD (target ≈2.17)</th><th className="px-3 py-2">Mode-mass err ↓</th></tr>
              </thead>
              <tbody className="divide-y divide-border">
                {rows.map((row) => (
                  <tr key={`${row.sampler}-${row.nfe}`}>
                    <th scope="row" className="px-3 py-2 font-medium">{SAMPLERS.find((s) => s.id === row.sampler)?.label}</th>
                    <td className="px-3 py-2 font-mono">{row.nfe}</td>
                    <td className="px-3 py-2 font-mono">{row.wasserstein.toFixed(3)}</td>
                    <td className="px-3 py-2 font-mono">{row.sd.toFixed(2)}</td>
                    <td className="px-3 py-2 font-mono">{row.modeMassError.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-muted-foreground">
            Read the ancestral row honestly: exact posteriors make subsequence sampling exact, so its flat line is a statement about oracles, not about learned DDPM chains. DDIM η=0 is fully deterministic given the terminal draw; η interpolates toward DDPM-style noise injection.
          </p>
          <details className="rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
            <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): why ancestral skipping is exact with oracles, and what DDIM trades</summary>
            <p className="mt-2">
              The ancestral sampler composes exact posteriors p(x_t′|x_t) over a subsequence t=T→…→0: each factor is the true conditional of the marginal chain, so their composition telescopes to the true marginal at every intermediate time — skipping steps changes nothing distributionally, leaving only Monte Carlo error (~1/√300). DDIM instead reuses the ε̂ implied by the current point: decompose x_t into predicted x̂₀ plus noise direction ε̂, then re-noise to the target level ᾱ_t′ with fresh noise σz whose scale η interpolates deterministic (η=0, DDIM) and DDPM-like (η=1) ancestral variance. With an exact ε̂ this jump is also marginal-consistent in the limit of small steps, but at NFE=2 the two giant jumps incur discretization error that vanishes as the subsequence refines. Learned models break the ancestral exactness first: their reverse kernels are trained only between neighboring timesteps, so skipping compounds untrained transitions — the practical reason DDIM-style updates exist.
            </p>
          </details>
          <p className="text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the sampler subsection: KaTeX W₁/DDIM formulas, best-at-NFE-2 prediction, step strip, expandable telescoping/discretization derivation, chart highlighting, SVG + Python exports) · live computation uses only the current browser page. Next in this lab: image diffusion below (follow-up audit).</p>
        </div>
      )}
    </section>
  );
}
