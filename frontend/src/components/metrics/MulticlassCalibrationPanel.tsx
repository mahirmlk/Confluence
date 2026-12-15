"use client";

import React, { useMemo, useState } from "react";
import type { MulticlassTemperatureCalibrationResult, LocalRuntimeProvenance } from "@confluence/compute-core/local-ml";

function reliabilityPoints(
  bins: MulticlassTemperatureCalibrationResult["raw_per_class_bins"][number],
) {
  const width = 520;
  const height = 240;
  const pad = { left: 38, right: 12, top: 12, bottom: 30 };
  const px = (v: number) => pad.left + v * (width - pad.left - pad.right);
  const py = (v: number) => pad.top + (1 - v) * (height - pad.top - pad.bottom);
  const points = bins
    .filter((b) => b.count > 0 && b.mean_predicted !== null && b.empirical_rate !== null)
    .map((b) => `${px(b.mean_predicted as number).toFixed(1)},${py(b.empirical_rate as number).toFixed(1)}`)
    .join(" ");
  return { width, height, pad, px, py, points };
}

export function MulticlassCalibrationPanel({
  result,
  provenance,
  inputDescription,
  nBins,
  loading,
  error,
  progress,
  onNBinsChange,
  onRun,
  onCancel,
}: {
  result: MulticlassTemperatureCalibrationResult | null;
  provenance: LocalRuntimeProvenance | null;
  inputDescription: string;
  nBins: number;
  loading: boolean;
  error: string;
  progress: string;
  onNBinsChange: (value: number) => void;
  onRun: () => void;
  onCancel: () => void;
}) {
  const [classIndex, setClassIndex] = useState(0);
  const worstClass = useMemo(() => {
    if (!result) return 0;
    let worst = 0;
    result.raw.per_class_ece.forEach((ece, index) => {
      if (ece > (result.raw.per_class_ece[worst] ?? 0)) worst = index;
    });
    return worst;
  }, [result]);
  const shownClass = result ? Math.min(classIndex, result.n_classes - 1) : 0;
  const plot = result ? reliabilityPoints(result.raw_per_class_bins[shownClass] ?? []) : null;
  const fittedPlot = result ? reliabilityPoints(result.fitted_per_class_bins[shownClass] ?? []) : null;

  return (
    <section className="space-y-4" aria-labelledby="multiclass-calibration-title">
      <div>
        <h2 id="multiclass-calibration-title" className="text-sm font-semibold text-foreground">Multiclass temperature calibration - local</h2>
        <p className="mt-1 text-xs text-muted-foreground">
          The base model fits the 60% train split; a single temperature T is fit on the separate 20% calibration split by
          minimizing multiclass NLL after dividing class scores by T; raw vs tempered probabilities are compared on the
          untouched 20% test split. Temperature scaling cannot change the argmax, so accuracy is identical by construction —
          only probability quality (log loss, Brier, per-class calibration) moves, and any movement is measured, not assumed.
        </p>
        <p className="mt-1 text-xs text-muted-foreground">{inputDescription}</p>
      </div>

      <div className="grid gap-3 sm:grid-cols-2">
        <label className="text-xs text-muted-foreground">
          Reliability bins <output className="font-mono text-foreground">{nBins}</output>
          <input aria-label="Multiclass reliability bins" type="range" min={5} max={20} step={1} value={nBins} onChange={(event) => onNBinsChange(Number(event.target.value))} className="mt-1 w-full accent-[var(--data-blue)]" />
        </label>
        {result && (
          <label className="text-xs text-muted-foreground">
            Reliability class (one-vs-rest)
            <select aria-label="Reliability class" value={shownClass} onChange={(event) => setClassIndex(Number(event.target.value))} className="mt-1 min-h-9 w-full rounded-md border border-border bg-background px-2 text-foreground">
              {result.classes.map((label, index) => (
                <option key={label} value={index}>class {label}{index === worstClass ? " (worst raw ECE)" : ""}</option>
              ))}
            </select>
          </label>
        )}
      </div>

      <div className="flex flex-wrap gap-2">
        <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs font-medium text-foreground disabled:opacity-50">
          {loading ? "Running…" : "Fit temperature and evaluate"}
        </button>
        <button type="button" onClick={onCancel} disabled={!loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs text-foreground disabled:opacity-50">
          Cancel
        </button>
      </div>

      {progress && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress}</p>}
      {error && <p className="text-xs text-destructive" role="alert">Multiclass temperature calibration unavailable: {error}</p>}

      {result && provenance && (
        <p className="break-all text-[11px] text-muted-foreground">
          {provenance.engine} · seed {provenance.seed} · train {result.n_train} · calibration {result.n_calibration} · test {result.n_test} untouched · T = {result.temperature.toFixed(3)}
        </p>
      )}

      {result && plot && fittedPlot && (
        <>
          <figure aria-labelledby="multiclass-cal-caption">
            <div className="overflow-x-auto rounded-lg border border-border bg-background">
              <svg viewBox={`0 0 ${plot.width} ${plot.height}`} className="h-auto w-full" role="img" aria-labelledby="multiclass-cal-title multiclass-cal-desc">
                <title id="multiclass-cal-title">One-vs-rest reliability diagram for class {result.classes[shownClass]}: raw versus temperature-scaled probabilities</title>
                <desc id="multiclass-cal-desc">Mean predicted probability for class {result.classes[shownClass]} against its empirical rate per bin. The dashed diagonal is perfect calibration. Raw probabilities (amber) vs tempered (blue), fit without test data.</desc>
                <rect width={plot.width} height={plot.height} fill="var(--background)" />
                <line x1={plot.px(0)} y1={plot.py(0)} x2={plot.px(1)} y2={plot.py(1)} stroke="currentColor" strokeOpacity="0.35" strokeDasharray="4 3" />
                <line x1={plot.pad.left} x2={plot.width - plot.pad.right} y1={plot.py(0)} y2={plot.py(0)} stroke="currentColor" strokeOpacity="0.2" />
                <line x1={plot.pad.left} x2={plot.pad.left} y1={plot.pad.top} y2={plot.height - plot.pad.bottom} stroke="currentColor" strokeOpacity="0.2" />
                <polyline points={plot.points} fill="none" stroke="var(--data-amber)" strokeWidth="2.5" />
                <polyline points={fittedPlot.points} fill="none" stroke="var(--data-blue)" strokeWidth="2.5" />
                <text x={plot.width - plot.pad.right} y={plot.height - 8} textAnchor="end" className="fill-muted-foreground" fontSize="10">mean predicted (class {result.classes[shownClass]})</text>
                <text x={plot.pad.left} y={plot.height - 8} className="fill-muted-foreground" fontSize="10">0</text>
              </svg>
            </div>
            <figcaption id="multiclass-cal-caption" className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
              <span><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: "var(--data-amber)" }} />raw model</span>
              <span><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: "var(--data-blue)" }} />tempered (T = {result.temperature.toFixed(3)})</span>
              <span>dashed: perfect calibration</span>
            </figcaption>
          </figure>
          <p className="text-xs text-muted-foreground">{result.method_description} {result.score_semantics} Calibration-split NLL: raw {result.calibration_nll_raw.toFixed(4)} → fitted {result.calibration_nll_fitted.toFixed(4)} (fit on calibration split only; by construction the fitted value never exceeds the raw there).</p>
          <dl className="grid gap-2 text-sm sm:grid-cols-3">
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Log loss raw → fitted</dt><dd className="mt-1 font-mono text-lg">{result.raw.log_loss.toFixed(4)} → {result.fitted.log_loss.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Brier raw → fitted</dt><dd className="mt-1 font-mono text-lg">{result.raw.brier.toFixed(4)} → {result.fitted.brier.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Macro OvR ECE raw → fitted</dt><dd className="mt-1 font-mono text-lg">{result.raw.macro_ovr_ece.toFixed(4)} → {result.fitted.macro_ovr_ece.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Accuracy raw = fitted</dt><dd className="mt-1 font-mono text-lg">{result.raw.accuracy.toFixed(4)} = {result.fitted.accuracy.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Temperature T</dt><dd className="mt-1 font-mono text-lg">{result.temperature.toFixed(3)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Per-class ECE raw → fitted</dt><dd className="mt-1 font-mono text-sm">{result.classes.map((label, i) => `${label}: ${(result.raw.per_class_ece[i] ?? 0).toFixed(3)} → ${(result.fitted.per_class_ece[i] ?? 0).toFixed(3)}`).join(" · ")}</dd></div>
          </dl>
          <p className="text-xs text-muted-foreground">
            Temperature scaling moves every class probability through one shared divisor, so it can fix global over/under-confidence but not class-specific miscalibration — per-class ECE above shows where that limit bites on this fixture. Mapped-CSV and binary sources use the sibling panels; this diagnostic is scoped to the seeded multiclass fixtures.
          </p>
        </>
      )}
    </section>
  );
}
