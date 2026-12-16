"use client";

import React from "react";
import type { FittedCalibrationResult, LocalFittedCalibrationRequest, LocalRuntimeProvenance } from "@confluence/compute-core/local-ml";

function reliabilityPlot(result: FittedCalibrationResult) {
  const width = 520;
  const height = 240;
  const pad = { left: 38, right: 12, top: 12, bottom: 30 };
  const px = (v: number) => pad.left + v * (width - pad.left - pad.right);
  const py = (v: number) => pad.top + (1 - v) * (height - pad.top - pad.bottom);
  const points = (bins: FittedCalibrationResult["raw_bins"]) => bins
    .filter((b) => b.count > 0 && b.mean_predicted !== null && b.empirical_rate !== null)
    .map((b) => `${px(b.mean_predicted as number).toFixed(1)},${py(b.empirical_rate as number).toFixed(1)}`)
    .join(" ");
  return { width, height, pad, px, py, raw: points(result.raw_bins), fitted: points(result.fitted_bins) };
}

export function FittedCalibrationPanel({
  result,
  provenance,
  inputDescription,
  method,
  nBins,
  loading,
  error,
  progress,
  onMethodChange,
  onNBinsChange,
  onRun,
  onCancel,
}: {
  result: FittedCalibrationResult | null;
  provenance: LocalRuntimeProvenance | null;
  inputDescription: string;
  method: LocalFittedCalibrationRequest["method"];
  nBins: number;
  loading: boolean;
  error: string;
  progress: string;
  onMethodChange: (value: LocalFittedCalibrationRequest["method"]) => void;
  onNBinsChange: (value: number) => void;
  onRun: () => void;
  onCancel: () => void;
}) {
  const plot = result ? reliabilityPlot(result) : null;
  return (
    <section className="space-y-4" aria-labelledby="fitted-calibration-title">
      <div>
        <h2 id="fitted-calibration-title" className="text-sm font-semibold text-foreground">Fitted calibration — local</h2>
        <p className="mt-1 text-xs text-muted-foreground">
          The base model fits the 60% train split; a Platt (sigmoid) or isotonic calibrator fits the separate 20% calibration split; raw vs fitted probabilities are compared on the untouched 20% test split. Calibration never touches test data — ECE/Brier/log-loss improvements below are measured, not assumed.
        </p>
        <p className="mt-1 text-xs text-muted-foreground">{inputDescription}</p>
      </div>

      <div className="grid gap-3 sm:grid-cols-2">
        <label className="text-xs text-muted-foreground">
          Calibrator
          <select value={method} onChange={(event) => onMethodChange(event.target.value as LocalFittedCalibrationRequest["method"])} className="mt-1 min-h-9 w-full rounded-md border border-border bg-background px-2 text-foreground">
            <option value="sigmoid">Platt (sigmoid)</option>
            <option value="isotonic">Isotonic</option>
          </select>
        </label>
        <label className="text-xs text-muted-foreground">
          Reliability bins <output className="font-mono text-foreground">{nBins}</output>
          <input aria-label="Reliability bins" type="range" min={5} max={20} step={1} value={nBins} onChange={(event) => onNBinsChange(Number(event.target.value))} className="mt-1 w-full accent-[var(--data-blue)]" />
        </label>
      </div>

      <div className="flex flex-wrap gap-2">
        <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs font-medium text-foreground disabled:opacity-50">
          {loading ? "Running…" : "Fit calibration and evaluate"}
        </button>
        <button type="button" onClick={onCancel} disabled={!loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs text-foreground disabled:opacity-50">
          Cancel
        </button>
      </div>

      {progress && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress}</p>}
      {error && <p className="text-xs text-destructive" role="alert">Fitted calibration unavailable: {error}</p>}

      {result && provenance && (
        <p className="break-all text-[11px] text-muted-foreground">
          {provenance.engine} · seed {provenance.seed} · train {result.n_train} · calibration {result.n_calibration} · test {result.n_test} untouched
        </p>
      )}

      {result && plot && (
        <>
          <figure aria-labelledby="fitted-cal-caption">
            <div className="overflow-x-auto rounded-lg border border-border bg-background">
              <svg viewBox={`0 0 ${plot.width} ${plot.height}`} className="h-auto w-full" role="img" aria-labelledby="fitted-cal-title fitted-cal-desc">
                <title id="fitted-cal-title">Reliability diagram: raw versus fitted probabilities on the untouched test split</title>
                <desc id="fitted-cal-desc">Mean predicted probability against empirical positive rate per bin. The dashed diagonal is perfect calibration. Raw probabilities (amber) vs {result.method} fitted (blue), each fit without test data.</desc>
                <rect width={plot.width} height={plot.height} fill="var(--background)" />
                <line x1={plot.px(0)} y1={plot.py(0)} x2={plot.px(1)} y2={plot.py(1)} stroke="currentColor" strokeOpacity="0.35" strokeDasharray="4 3" />
                <line x1={plot.pad.left} x2={plot.width - plot.pad.right} y1={plot.py(0)} y2={plot.py(0)} stroke="currentColor" strokeOpacity="0.2" />
                <line x1={plot.pad.left} x2={plot.pad.left} y1={plot.pad.top} y2={plot.height - plot.pad.bottom} stroke="currentColor" strokeOpacity="0.2" />
                <polyline points={plot.raw} fill="none" stroke="var(--data-amber)" strokeWidth="2.5" />
                <polyline points={plot.fitted} fill="none" stroke="var(--data-blue)" strokeWidth="2.5" />
                <text x={plot.width - plot.pad.right} y={plot.height - 8} textAnchor="end" className="fill-muted-foreground" fontSize="10">mean predicted</text>
                <text x={plot.pad.left} y={plot.height - 8} className="fill-muted-foreground" fontSize="10">0</text>
              </svg>
            </div>
            <figcaption id="fitted-cal-caption" className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
              <span><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: "var(--data-amber)" }} />raw model</span>
              <span><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: "var(--data-blue)" }} />fitted ({result.method})</span>
              <span>dashed: perfect calibration</span>
            </figcaption>
          </figure>
          <p className="text-xs text-muted-foreground">{result.method_description} {result.score_semantics}</p>
          <dl className="grid gap-2 text-sm sm:grid-cols-3">
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">ECE raw → fitted</dt><dd className="mt-1 font-mono text-lg">{result.raw.ece.toFixed(4)} → {result.fitted.ece.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Brier raw → fitted</dt><dd className="mt-1 font-mono text-lg">{result.raw.brier.toFixed(4)} → {result.fitted.brier.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Log loss raw → fitted</dt><dd className="mt-1 font-mono text-lg">{result.raw.log_loss.toFixed(4)} → {result.fitted.log_loss.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Accuracy @0.5 raw</dt><dd className="mt-1 font-mono text-lg">{result.raw.accuracy_at_0_5.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Accuracy @0.5 fitted</dt><dd className="mt-1 font-mono text-lg">{result.fitted.accuracy_at_0_5.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">ECE improvement</dt><dd className="mt-1 font-mono text-lg">{result.ece_improvement >= 0 ? "+" : ""}{result.ece_improvement.toFixed(4)}</dd></div>
          </dl>
          <p className="text-xs text-muted-foreground">
            Negative improvement means fitting hurt on this test split — possible with a small calibration set or an already-calibrated base model, and exactly why the calibrator is evaluated untouched. Isotonic maps need more calibration data than Platt scaling.
          </p>
        </>
      )}
    </section>
  );
}
