"use client";

import Link from "next/link";
import { FormEvent, useMemo, useState } from "react";
import { runForecastExperiment, type ForecastConfig, type ForecastResult } from "@/lib/forecast/baselines.mjs";

const DEFAULT_CONFIG: ForecastConfig = {
  length: 96,
  period: 12,
  trainingFraction: 0.75,
  seed: 42,
  level: 18,
  trendPerStep: 0.11,
  seasonalAmplitude: 3.5,
  noiseStd: 0.75,
};

const SERIES_COLORS = {
  train: "#475569",
  actual: "#0f766e",
  naive: "#dc2626",
  seasonalNaive: "#7c3aed",
  linearTrend: "#2563eb",
};

function pathFor(values: number[], xIndices: number[], x: (index: number) => number, y: (value: number) => number): string {
  return values.map((value, index) => `${index === 0 ? "M" : "L"}${x(xIndices[index]).toFixed(2)},${y(value).toFixed(2)}`).join(" ");
}

function ForecastChart({ result }: { result: ForecastResult }) {
  const width = 760;
  const height = 300;
  const left = 48;
  const right = 18;
  const top = 18;
  const bottom = 34;
  const all = [
    ...result.series,
    ...result.predictions.naive,
    ...result.predictions.seasonalNaive,
    ...result.predictions.linearTrend,
  ];
  const low = Math.min(...all);
  const high = Math.max(...all);
  const span = high - low || 1;
  const x = (index: number) => left + (index / (result.series.length - 1)) * (width - left - right);
  const y = (value: number) => top + ((high - value) / span) * (height - top - bottom);
  const trainIndices = Array.from({ length: result.splitIndex }, (_, index) => index);
  const testIndices = Array.from({ length: result.actual.length }, (_, offset) => result.splitIndex + offset);
  const splitX = x(result.splitIndex - 0.5);

  return (
    <figure className="space-y-3" aria-labelledby="forecast-chart-caption">
      <div className="overflow-x-auto rounded-lg border border-border bg-background p-2">
        <svg viewBox={`0 0 ${width} ${height}`} className="min-w-[620px] w-full" role="img" aria-labelledby="forecast-chart-title forecast-chart-desc">
          <title id="forecast-chart-title">Training series and chronological holdout forecasts</title>
          <desc id="forecast-chart-desc">The solid teal line shows observed holdout values. Red, purple, and blue lines show naive, seasonal naive, and least-squares linear trend predictions. The dashed vertical line marks the first holdout time step.</desc>
          {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
            const yy = top + fraction * (height - top - bottom);
            const value = high - fraction * span;
            return <g key={fraction}>
              <line x1={left} x2={width - right} y1={yy} y2={yy} stroke="currentColor" opacity="0.12" />
              <text x={left - 7} y={yy + 4} textAnchor="end" fontSize="10" fill="currentColor" opacity="0.7">{value.toFixed(1)}</text>
            </g>;
          })}
          <line x1={splitX} x2={splitX} y1={top} y2={height - bottom} stroke="#64748b" strokeDasharray="5 5" />
          <text x={splitX + 5} y={top + 12} fontSize="10" fill="currentColor">train → holdout</text>
          <path d={pathFor(result.training, trainIndices, x, y)} fill="none" stroke={SERIES_COLORS.train} strokeWidth="1.8" />
          <path d={pathFor(result.actual, testIndices, x, y)} fill="none" stroke={SERIES_COLORS.actual} strokeWidth="2.7" />
          <path d={pathFor(result.predictions.naive, testIndices, x, y)} fill="none" stroke={SERIES_COLORS.naive} strokeWidth="1.8" strokeDasharray="5 3" />
          <path d={pathFor(result.predictions.seasonalNaive, testIndices, x, y)} fill="none" stroke={SERIES_COLORS.seasonalNaive} strokeWidth="1.8" strokeDasharray="5 3" />
          <path d={pathFor(result.predictions.linearTrend, testIndices, x, y)} fill="none" stroke={SERIES_COLORS.linearTrend} strokeWidth="1.8" strokeDasharray="5 3" />
          <text x={left} y={height - 9} fontSize="10" fill="currentColor" opacity="0.7">time step 0</text>
          <text x={width - right} y={height - 9} textAnchor="end" fontSize="10" fill="currentColor" opacity="0.7">{result.series.length - 1}</text>
        </svg>
      </div>
      <figcaption id="forecast-chart-caption" className="text-xs leading-5 text-muted-foreground">
        Solid gray: training observations. Solid teal: held-out observations. Dashed lines: forecasts generated from training data only. The boundary is chronological.
      </figcaption>
      <ul className="flex flex-wrap gap-x-4 gap-y-2 text-xs" aria-label="Chart legend">
        {([
          ["Training observations", SERIES_COLORS.train],
          ["Holdout observations", SERIES_COLORS.actual],
          ["Naive", SERIES_COLORS.naive],
          ["Seasonal naive", SERIES_COLORS.seasonalNaive],
          ["Linear trend", SERIES_COLORS.linearTrend],
        ] as const).map(([label, color]) => <li key={label} className="flex items-center gap-2"><span className="inline-block h-0.5 w-5" style={{ backgroundColor: color }} />{label}</li>)}
      </ul>
    </figure>
  );
}

export default function ForecastLab() {
  const [draft, setDraft] = useState<ForecastConfig>(DEFAULT_CONFIG);
  const [result, setResult] = useState<ForecastResult>(() => runForecastExperiment(DEFAULT_CONFIG));
  const [error, setError] = useState("");
  const isStale = useMemo(() => JSON.stringify(draft) !== JSON.stringify(result.config), [draft, result.config]);

  const update = (key: keyof ForecastConfig, value: number) => {
    setDraft((current) => ({ ...current, [key]: value }));
  };

  const run = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    try {
      const next = runForecastExperiment(draft);
      setResult(next);
      setError("");
    } catch (runError) {
      setError(runError instanceof Error ? runError.message : "Could not run this configuration.");
    }
  };

  const methods = [
    { key: "naive" as const, name: "Naive", description: "Repeat the final training observation across the holdout." },
    { key: "seasonalNaive" as const, name: "Seasonal naive", description: "Repeat the final observed seasonal cycle; no holdout values are used." },
    { key: "linearTrend" as const, name: "Linear trend", description: `Ordinary least-squares line fitted on ${result.splitIndex} training observations.` },
  ];

  return (
    <main className="min-h-screen bg-background text-foreground">
      <div className="mx-auto max-w-6xl space-y-7 px-4 py-8 md:px-8 md:py-12">
        <header className="space-y-3">
          <Link href="/app" className="text-sm text-muted-foreground underline underline-offset-4 hover:text-foreground">← Back to the ML workspace</Link>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-3xl font-semibold tracking-tight">Forecasting baselines</h1>
            <span className="rounded-full border border-border bg-muted/50 px-2.5 py-1 text-xs font-medium">Local · synthetic data</span>
          </div>
          <p className="max-w-3xl text-sm leading-6 text-muted-foreground">Start with simple forecasts and test them on later time steps. This experiment uses a seeded synthetic trend, sinusoid, and Gaussian noise; it does not use a public dataset or a remote model.</p>
        </header>

        <section className="grid gap-5 lg:grid-cols-[minmax(260px,0.72fr)_minmax(0,1.6fr)]">
          <form onSubmit={run} className="h-fit space-y-4 rounded-xl border border-border bg-card p-5" aria-labelledby="controls-title">
            <div>
              <h2 id="controls-title" className="text-lg font-semibold">Series and split</h2>
              <p className="mt-1 text-xs leading-5 text-muted-foreground">Changing controls marks the displayed run stale. Run again to recompute.</p>
            </div>
            <label className="block text-sm" htmlFor="forecast-length">Number of time steps</label>
            <input id="forecast-length" type="number" min={48} max={240} step={12} value={draft.length} onChange={(event) => update("length", Number(event.target.value))} className="w-full rounded-md border border-border bg-background px-3 py-2" />

            <label className="block text-sm" htmlFor="forecast-period">Seasonal period</label>
            <input id="forecast-period" type="number" min={2} max={24} value={draft.period} onChange={(event) => update("period", Number(event.target.value))} className="w-full rounded-md border border-border bg-background px-3 py-2" aria-describedby="forecast-period-help" />
            <p id="forecast-period-help" className="-mt-3 text-xs text-muted-foreground">Training needs at least two complete cycles.</p>

            <label className="block text-sm" htmlFor="forecast-training">Training fraction: {(draft.trainingFraction * 100).toFixed(0)}%</label>
            <input id="forecast-training" type="range" min={60} max={85} step={5} value={draft.trainingFraction * 100} onChange={(event) => update("trainingFraction", Number(event.target.value) / 100)} className="w-full accent-primary" />

            <label className="block text-sm" htmlFor="forecast-seed">Seed</label>
            <input id="forecast-seed" type="number" min={0} max={2147483647} value={draft.seed} onChange={(event) => update("seed", Number(event.target.value))} className="w-full rounded-md border border-border bg-background px-3 py-2" />

            <div className="grid grid-cols-2 gap-3">
              <label className="text-sm">Level
                <input type="number" step="0.5" min={-1000} max={1000} value={draft.level} onChange={(event) => update("level", Number(event.target.value))} className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2" />
              </label>
              <label className="text-sm">Trend / step
                <input type="number" step="0.05" min={-20} max={20} value={draft.trendPerStep} onChange={(event) => update("trendPerStep", Number(event.target.value))} className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2" />
              </label>
              <label className="text-sm">Seasonal amplitude
                <input type="number" step="0.5" min={0} max={100} value={draft.seasonalAmplitude} onChange={(event) => update("seasonalAmplitude", Number(event.target.value))} className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2" />
              </label>
              <label className="text-sm">Noise standard deviation
                <input type="number" step="0.1" min={0} max={50} value={draft.noiseStd} onChange={(event) => update("noiseStd", Number(event.target.value))} className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2" />
              </label>
            </div>
            {error && <p role="alert" className="rounded-md border border-destructive/40 bg-destructive/5 p-3 text-sm">{error}</p>}
            <button type="submit" className="w-full rounded-md bg-primary px-4 py-2.5 text-sm font-medium text-primary-foreground">Run local forecast</button>
          </form>

          <div className="space-y-5 rounded-xl border border-border bg-card p-5 md:p-6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-lg font-semibold">Observed series and holdout</h2>
                <p className="text-xs text-muted-foreground">{result.config.length} points · {result.splitIndex} train · {result.actual.length} test · seed {result.config.seed}</p>
              </div>
              {isStale && <span role="status" className="rounded-full border border-amber-700/30 bg-amber-500/10 px-2.5 py-1 text-xs text-amber-900 dark:text-amber-200">Displayed result is stale</span>}
            </div>
            <ForecastChart result={result} />
            <div className="overflow-x-auto">
              <table className="w-full min-w-[540px] border-collapse text-left text-sm">
                <caption className="mb-2 text-left text-sm font-semibold">Held-out errors, computed on the same chronological test window</caption>
                <thead><tr className="border-b border-border text-xs text-muted-foreground"><th scope="col" className="py-2 pr-3">Baseline</th><th scope="col" className="px-3 py-2">MAE ↓</th><th scope="col" className="px-3 py-2">RMSE ↓</th><th scope="col" className="px-3 py-2">sMAPE (%) ↓</th></tr></thead>
                <tbody>{methods.map((method) => {
                  const metric = result.metrics[method.key];
                  return <tr key={method.key} className="border-b border-border/70">
                    <th scope="row" className="py-3 pr-3 align-top font-medium"><span className="block">{method.name}</span><span className="mt-1 block max-w-xs text-xs font-normal leading-5 text-muted-foreground">{method.description}</span></th>
                    <td className="px-3 py-3 font-mono tabular-nums">{metric.mae.toFixed(3)}</td>
                    <td className="px-3 py-3 font-mono tabular-nums">{metric.rmse.toFixed(3)}</td>
                    <td className="px-3 py-3 font-mono tabular-nums">{metric.smapePercent.toFixed(2)}</td>
                  </tr>;
                })}</tbody>
              </table>
            </div>
            <p className="text-xs leading-5 text-muted-foreground">The seasonal-naive forecast repeats the final training cycle for the full holdout horizon. The linear trend fit uses training observations only. Lower error on this one synthetic split does not establish that a method is generally better.</p>
          </div>
        </section>

        <section className="grid gap-4 md:grid-cols-3" aria-label="Forecasting concepts">
          <article className="rounded-xl border border-border bg-card p-5"><h2 className="font-semibold">Chronology matters</h2><p className="mt-2 text-sm leading-6 text-muted-foreground">The first {result.splitIndex} points train the baselines. Later points form the holdout. Training is never shuffled across time.</p></article>
          <article className="rounded-xl border border-border bg-card p-5"><h2 className="font-semibold">Simple baselines first</h2><p className="mt-2 text-sm leading-6 text-muted-foreground">A seasonal naive forecast repeats a cycle already observed before the holdout. A least-squares line estimates slope and intercept from training values only.</p></article>
          <article className="rounded-xl border border-border bg-card p-5"><h2 className="font-semibold">Error scale matters</h2><p className="mt-2 text-sm leading-6 text-muted-foreground">MAE and RMSE use the series units. sMAPE averages symmetric percentage error; an actual/prediction pair of zero contributes zero, with no denominator epsilon.</p></article>
        </section>

        <footer className="space-y-2 border-t border-border pt-4 text-xs leading-5 text-muted-foreground">
          <p>{result.provenance} The synthetic series has no injected anomalies. Anomaly scoring, walk-forward folds, prediction intervals, and imported datasets are not part of this slice.</p>
          <p>Reference: <a className="underline underline-offset-4 hover:text-foreground" href="https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.TimeSeriesSplit.html" target="_blank" rel="noreferrer">scikit-learn 1.6.1 TimeSeriesSplit documentation</a>.</p>
        </footer>
      </div>
    </main>
  );
}
