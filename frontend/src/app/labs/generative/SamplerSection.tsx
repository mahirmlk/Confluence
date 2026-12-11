"use client";

import { useState } from "react";
import {
  runSamplerComparison,
  type SamplerKind,
} from "./sampler-core.mjs";

const SAMPLERS: Array<{ id: SamplerKind; label: string; color: string }> = [
  { id: "ddim-eta0", label: "DDIM η=0 (deterministic)", color: "#2563eb" },
  { id: "ddim-eta0.5", label: "DDIM η=0.5", color: "#7c3aed" },
  { id: "ddim-eta1", label: "DDIM η=1 (DDPM-like noise)", color: "#d97706" },
  { id: "ancestral", label: "Ancestral subsequence (exact posterior)", color: "#059669" },
];

const NFE_GRID = [2, 4, 8, 16, 32, 64];

interface RowResult {
  sampler: SamplerKind;
  nfe: number;
  wasserstein: number;
  sd: number;
  modeMassError: number;
}

function W1Chart({ rows }: { rows: RowResult[] }) {
  const width = 560;
  const height = 200;
  const margins = { left: 46, right: 14, top: 12, bottom: 28 };
  const maxW = Math.max(0.5, ...rows.map((r) => r.wasserstein));
  const px = (nfe: number) => margins.left + (Math.log2(nfe) / Math.log2(64)) * (width - margins.left - margins.right);
  const py = (w: number) => margins.top + (1 - w / maxW) * (height - margins.top - margins.bottom);
  return (
    <figure aria-labelledby="sampler-chart-caption">
      <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-labelledby="sampler-chart-title sampler-chart-desc">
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
          return <path key={sampler.id} d={path} fill="none" stroke={sampler.color} strokeWidth="2" />;
        })}
      </svg>
      <figcaption id="sampler-chart-caption" className="mt-1 flex flex-wrap gap-4 text-xs text-muted-foreground">
        {SAMPLERS.map((sampler) => (
          <span key={sampler.id}><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: sampler.color }} />{sampler.label}</span>
        ))}
        <span>x: NFE (log₂ scale) · y: W₁ to analytic target</span>
      </figcaption>
    </figure>
  );
}

export function SamplerSection() {
  const [rows, setRows] = useState<RowResult[]>([]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");

  const runAll = async () => {
    if (running) return;
    setRunning(true);
    setError("");
    setRows([]);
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
        All samplers start from the exact terminal marginal of this lab&apos;s three-mode mixture and use <strong className="text-foreground">oracle</strong> posteriors (exact x̂₀ / exact component conditionals) — a learned ε-network would add its own approximation error on top of everything below. That isolation is the point: DDIM&apos;s error here is pure time-discretization (worse at NFE 2, converging by NFE 16–64), while ancestral subsequence sampling with exact posteriors is distributionally exact at any NFE, leaving only Monte Carlo error at 300 samples. Quality is the 1-D Wasserstein distance to the analytic target CDF, plus mode-mass deviation. In learned models the ancestral chain cannot skip steps this way — its reverse kernels are only trained for neighboring timesteps — which is why DDIM exists.
      </p>
      <button type="button" onClick={() => void runAll()} disabled={running} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">
        {running ? "Running comparison…" : "Run sampler × NFE comparison (300 samples each)"}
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
        </div>
      )}
    </section>
  );
}
