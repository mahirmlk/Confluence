"use client";

import React from "react";
import type { LocalCalibrationResult } from "@confluence/compute-core/local-ml";
import type { LocalRuntimeProvenance } from "@confluence/compute-core/local-ml";

const CHART = { left: 32, top: 10, size: 190 };
const point = (value: number) => CHART.left + value * CHART.size;
const yPoint = (value: number) => CHART.top + (1 - value) * CHART.size;

export function LocalCalibrationPanel({
  result,
  provenance,
  inputDescription,
  bins,
  loading,
  error,
  progress,
  onBinsChange,
  onRun,
  onCancel,
}: {
  result: LocalCalibrationResult | null;
  provenance: LocalRuntimeProvenance | null;
  inputDescription: string;
  bins: number;
  loading: boolean;
  error: string;
  progress: string;
  onBinsChange: (value: number) => void;
  onRun: () => void;
  onCancel: () => void;
}) {
  const plotted = result?.bins.filter((bin) => bin.count > 0
    && bin.mean_confidence !== null && bin.observed_positive_rate !== null) ?? [];
  const [thresholdValue, setThresholdValue] = React.useState(0.5);
  const thresholdCounts = result?.holdout_scores.reduce((counts, row) => {
    const predicted = row.probability >= thresholdValue;
    if (predicted && row.is_positive) counts.truePositive++;
    else if (predicted) counts.falsePositive++;
    else if (row.is_positive) counts.falseNegative++;
    else counts.trueNegative++;
    return counts;
  }, { truePositive: 0, falsePositive: 0, falseNegative: 0, trueNegative: 0 });
  type LinkedSelection = { kind: "bin"; index: number } | { kind: "cell"; cell: "TP" | "FP" | "FN" | "TN" } | null;
  const [selection, setSelection] = React.useState<LinkedSelection>(null);
  React.useEffect(() => { setSelection(null); }, [result]);
  const toggleSelection = (next: Exclude<LinkedSelection, null>) => {
    setSelection((current) => (current && current.kind === next.kind && JSON.stringify(current) === JSON.stringify(next) ? null : next));
  };
  const indexedScores = React.useMemo(
    () => (result?.holdout_scores ?? []).map((row, index) => ({ ...row, index })),
    [result],
  );
  const selectedBin = selection?.kind === "bin" ? result?.bins[selection.index] ?? null : null;
  const selectedRows = React.useMemo(() => {
    if (!result || !selection) return [];
    if (selection.kind === "bin" && selectedBin) {
      return indexedScores.filter((row) => row.probability >= selectedBin.lower
        && (selectedBin.upper >= 1 ? row.probability <= selectedBin.upper : row.probability < selectedBin.upper));
    }
    if (selection.kind === "cell") {
      return indexedScores.filter((row) => {
        const predicted = row.probability >= thresholdValue;
        if (selection.cell === "TP") return predicted && row.is_positive;
        if (selection.cell === "FP") return predicted && !row.is_positive;
        if (selection.cell === "FN") return !predicted && row.is_positive;
        return !predicted && !row.is_positive;
      });
    }
    return [];
  }, [result, selection, selectedBin, indexedScores, thresholdValue]);
  const predictedPositive = (thresholdCounts?.truePositive ?? 0) + (thresholdCounts?.falsePositive ?? 0);
  const precision = predictedPositive ? (thresholdCounts!.truePositive / predictedPositive) : null;
  const actualPositive = (thresholdCounts?.truePositive ?? 0) + (thresholdCounts?.falseNegative ?? 0);
  const recall = actualPositive ? (thresholdCounts!.truePositive / actualPositive) : null;
  const f1 = precision !== null && recall !== null && precision + recall > 0
    ? (2 * precision * recall) / (precision + recall) : null;
  const tp = thresholdCounts?.truePositive ?? 0;
  const fp = thresholdCounts?.falsePositive ?? 0;
  const fn = thresholdCounts?.falseNegative ?? 0;
  const tn = thresholdCounts?.trueNegative ?? 0;
  const actualNegative = tn + fp;
  const specificity = actualNegative ? tn / actualNegative : null;
  const balancedAccuracy = recall !== null && specificity !== null ? (recall + specificity) / 2 : null;
  const mccDenominator = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
  const mcc = mccDenominator > 0 ? (tp * tn - fp * fn) / mccDenominator : null;
  const advancedMetrics: { name: string; formula: string; value: string; unit: string }[] = [
    { name: "Accuracy", formula: "(TP + TN) / n", value: result ? `${(((tp + tn) / Math.max(result.n_test, 1))).toFixed(3)}` : "—", unit: "proportion" },
    { name: "Balanced accuracy", formula: "(recall + specificity) / 2", value: balancedAccuracy === null ? "undefined" : balancedAccuracy.toFixed(3), unit: "proportion" },
    { name: "Precision (PPV)", formula: "TP / (TP + FP)", value: precision === null ? "undefined" : precision.toFixed(3), unit: "proportion" },
    { name: "Recall (sensitivity, TPR)", formula: "TP / (TP + FN)", value: recall === null ? "undefined" : recall.toFixed(3), unit: "proportion" },
    { name: "Specificity (TNR)", formula: "TN / (TN + FP)", value: specificity === null ? "undefined" : specificity.toFixed(3), unit: "proportion" },
    { name: "False positive rate", formula: "FP / (FP + TN)", value: actualNegative ? (fp / actualNegative).toFixed(3) : "undefined", unit: "proportion" },
    { name: "False negative rate", formula: "FN / (FN + TP)", value: actualPositive ? (fn / actualPositive).toFixed(3) : "undefined", unit: "proportion" },
    { name: "Negative predictive value", formula: "TN / (TN + FN)", value: tn + fn ? (tn / (tn + fn)).toFixed(3) : "undefined", unit: "proportion" },
    { name: "F1", formula: "2·P·R / (P + R)", value: f1 === null ? "undefined" : f1.toFixed(3), unit: "proportion" },
    { name: "Matthews correlation (MCC)", formula: "(TP·TN − FP·FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN))", value: mcc === null ? "undefined" : mcc.toFixed(3), unit: "correlation [−1, 1]" },
    { name: "Support (actual + / −)", formula: "TP + FN / TN + FP", value: `${actualPositive} / ${actualNegative}`, unit: "holdout rows" },
    { name: "Predicted positive", formula: "TP + FP", value: `${predictedPositive} / ${result?.n_test ?? 0}`, unit: "holdout rows" },
  ];

  return (
    <section className="space-y-4" aria-labelledby="local-calibration-title">
      <div>
        <h2 id="local-calibration-title" className="text-sm font-semibold text-foreground">Reliability · local holdout</h2>
        <p className="mt-1 text-xs text-muted-foreground">
          The model is refit on 75% of {inputDescription}. The untouched 25% holdout supplies each point: predicted probability for class {result?.positive_class ?? "1"} on the horizontal axis and observed class frequency on the vertical axis. The diagonal is the ideal reference, not a fitted result.
        </p>
      </div>

      <div className="grid grid-cols-2 gap-2">
        <label className="text-xs text-muted-foreground">
          Uniform-width bins
          <select value={bins} onChange={(event) => onBinsChange(Number(event.target.value))} className="mt-1 min-h-9 w-full rounded-md border border-border bg-background px-2 text-foreground">
            {[5, 10, 15, 20].map((value) => <option key={value} value={value}>{value} bins</option>)}
          </select>
        </label>
        <div className="flex items-end text-[10px] text-muted-foreground">Empty bins remain visible in the table and are not plotted.</div>
      </div>

      <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md bg-primary px-3 py-2 text-xs font-medium text-primary-foreground disabled:opacity-50">
        {loading ? "Computing locally…" : result ? "Recompute holdout" : "Compute reliability"}
      </button>
      {loading && <><button type="button" onClick={onCancel} className="ml-2 min-h-9 rounded-md border border-border px-3 py-2 text-xs">Cancel</button><p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress || "Fitting the seeded classifier locally…"}</p></>}
      {error && <p className="text-xs text-destructive" role="alert">Local calibration diagnostics failed: {error}</p>}
      {result && result.n_bins !== bins && <p className="text-xs text-muted-foreground" role="status">Controls changed. The displayed result uses {result.n_bins} bins; recompute to use the selected setting.</p>}

      {result && <>
        <dl className="grid grid-cols-2 gap-2 text-xs">
          <div className="rounded-lg border border-border bg-card p-3"><dt className="text-muted-foreground">Brier score ↓</dt><dd className="mt-1 font-mono font-semibold">{result.brier_score.toFixed(4)}</dd></div>
          <div className="rounded-lg border border-border bg-card p-3"><dt className="text-muted-foreground">Log loss ↓</dt><dd className="mt-1 font-mono font-semibold">{result.log_loss.toFixed(4)}</dd></div>
        </dl>
        <p className="text-[10px] text-muted-foreground">Brier score is the mean squared error between the positive-class probability and its 0/1 outcome. Log loss is the mean negative log probability assigned to the observed class, so confident mistakes are penalized strongly.</p>
        <p className="text-[10px] text-muted-foreground">Scores use raw, uncalibrated model probabilities. Lower values are better for these metrics, but both reflect discrimination and outcome uncertainty as well as calibration.</p>
        <figure className="rounded-lg border border-border bg-card p-2" aria-labelledby="reliability-caption">
          <svg viewBox="0 0 240 224" className="mx-auto w-full max-w-[250px]" role="img" aria-label={`Reliability diagram with ${plotted.length} measured bins from a ${result.n_test}-row holdout. The dashed diagonal marks ideal calibration.`}>
            <line x1={point(0)} y1={yPoint(0)} x2={point(1)} y2={yPoint(1)} stroke="currentColor" strokeOpacity="0.35" strokeDasharray="4 4" />
            <line x1={point(0)} y1={yPoint(0)} x2={point(1)} y2={yPoint(0)} stroke="currentColor" strokeOpacity="0.55" />
            <line x1={point(0)} y1={yPoint(0)} x2={point(0)} y2={yPoint(1)} stroke="currentColor" strokeOpacity="0.55" />
            {[0, 0.5, 1].map((tick) => <g key={tick} className="fill-current text-muted-foreground text-[8px]"><text x={point(tick)} y="212" textAnchor="middle">{tick.toFixed(1)}</text><text x="25" y={yPoint(tick) + 3} textAnchor="end">{tick.toFixed(1)}</text></g>)}
            <text x="127" y="223" textAnchor="middle" className="fill-current text-muted-foreground text-[8px]">Mean predicted probability</text>
            <text x="8" y="105" textAnchor="middle" transform="rotate(-90 8 105)" className="fill-current text-muted-foreground text-[8px]">Observed positive rate</text>
            {plotted.map((bin, index) => {
              const binIndex = result.bins.indexOf(bin);
              const isSelected = selection?.kind === "bin" && selection.index === binIndex;
              return <circle key={`${bin.lower}-${index}`} cx={point(bin.mean_confidence!)} cy={yPoint(bin.observed_positive_rate!)} r={Math.min(7, 3 + Math.sqrt(bin.count) / 2)} className="fill-primary cursor-pointer" stroke={isSelected ? "var(--data-amber)" : "var(--background)"} strokeWidth={isSelected ? 2.5 : 1.5} onClick={() => toggleSelection({ kind: "bin", index: binIndex })}><title>{`${bin.count} holdout rows, mean probability ${bin.mean_confidence!.toFixed(3)}, observed rate ${bin.observed_positive_rate!.toFixed(3)} — select to list its rows`}</title></circle>;
            })}
          </svg>
          <figcaption id="reliability-caption" className="text-center text-[10px] text-muted-foreground">Measured circles are sized by holdout count. Dashed line is perfect reliability.</figcaption>
        </figure>

        <div className="overflow-x-auto rounded-lg border border-border p-2">
          <table className="w-full text-[10px]">
            <caption className="sr-only">Observed reliability by uniform probability bin for the held-out rows.</caption>
            <thead><tr><th scope="col" className="px-1 py-1 text-left">Probability bin</th><th scope="col" className="px-1 py-1 text-right">Rows</th><th scope="col" className="px-1 py-1 text-right">Mean score</th><th scope="col" className="px-1 py-1 text-right">Observed rate</th><th scope="col" className="px-1 py-1 text-right">Linked rows</th></tr></thead>
            <tbody>{result.bins.map((bin, binIndex) => <tr key={`${bin.lower}-${bin.upper}`} className={selection?.kind === "bin" && selection.index === binIndex ? "bg-secondary/70" : undefined}>
              <th scope="row" className="px-1 py-1 text-left font-medium">[{bin.lower.toFixed(2)}, {bin.upper.toFixed(2)}{bin.upper === 1 ? "]" : ")"}</th>
              <td className="px-1 py-1 text-right font-mono">{bin.count}</td>
              <td className="px-1 py-1 text-right font-mono">{bin.mean_confidence?.toFixed(3) ?? "—"}</td>
              <td className="px-1 py-1 text-right font-mono">{bin.observed_positive_rate?.toFixed(3) ?? "—"}</td>
              <td className="px-1 py-1 text-right"><button type="button" aria-pressed={selection?.kind === "bin" && selection.index === binIndex} onClick={() => toggleSelection({ kind: "bin", index: binIndex })} disabled={bin.count === 0} className="rounded border border-border px-1.5 py-0.5 text-[10px] hover:bg-secondary disabled:opacity-40">{selection?.kind === "bin" && selection.index === binIndex ? "Hide rows" : "Show rows"}</button></td>
            </tr>)}</tbody>
          </table>
        </div>
        <p className="text-[10px] text-muted-foreground">Stratified 75/25 split · {result.n_train} fit rows / {result.n_test} holdout rows · seed {result.random_state} · class {result.positive_class} is plotted. No calibrator was fitted. Repeatedly viewing this holdout and changing the model can overfit to it.</p>
        <div className="space-y-2 rounded-lg border border-border p-3" aria-labelledby="threshold-title">
          <h3 id="threshold-title" className="text-xs font-semibold">Decision threshold · same holdout</h3>
          <label className="block text-xs text-muted-foreground" htmlFor="calibration-threshold">Predict positive when class {result.positive_class} score ≥ <span className="font-mono text-foreground">{thresholdValue.toFixed(2)}</span></label>
          <input id="calibration-threshold" type="range" min="0" max="1" step="0.01" value={thresholdValue} onChange={(event) => setThresholdValue(Number(event.target.value))} className="w-full accent-primary" aria-valuetext={thresholdValue.toFixed(2)} />
          <div className="overflow-x-auto rounded border border-border">
            <table className="w-full min-w-[420px] text-[10px]">
              <caption className="sr-only">Threshold metrics at threshold {thresholdValue.toFixed(2)} with formulas and units</caption>
              <thead><tr><th scope="col" className="px-1.5 py-1 text-left">Metric</th><th scope="col" className="px-1.5 py-1 text-left">Formula (confusion counts)</th><th scope="col" className="px-1.5 py-1 text-right">Value</th><th scope="col" className="px-1.5 py-1 text-right">Unit</th></tr></thead>
              <tbody>{advancedMetrics.map((metric) => (
                <tr key={metric.name}>
                  <th scope="row" className="px-1.5 py-1 text-left font-medium">{metric.name}</th>
                  <td className="px-1.5 py-1 font-mono text-muted-foreground">{metric.formula}</td>
                  <td className="px-1.5 py-1 text-right font-mono">{metric.value}</td>
                  <td className="px-1.5 py-1 text-right text-muted-foreground">{metric.unit}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
          <div className="flex flex-wrap gap-1.5 text-[10px]" role="group" aria-label="Confusion cells at the current threshold">
            {(["TP", "FP", "FN", "TN"] as const).map((cell) => {
              const counts = thresholdCounts ?? { truePositive: 0, falsePositive: 0, falseNegative: 0, trueNegative: 0 };
              const count = cell === "TP" ? counts.truePositive : cell === "FP" ? counts.falsePositive : cell === "FN" ? counts.falseNegative : counts.trueNegative;
              const active = selection?.kind === "cell" && selection.cell === cell;
              return (
                <button key={cell} type="button" aria-pressed={active} onClick={() => toggleSelection({ kind: "cell", cell })} disabled={count === 0} className={`rounded border border-border px-1.5 py-0.5 font-mono hover:bg-secondary disabled:opacity-40 ${active ? "bg-primary/10 font-semibold" : ""}`}>
                  {cell} · {count}
                </button>
              );
            })}
          </div>
          <p className="text-[10px] text-muted-foreground">Threshold metrics are measured from the holdout scores, not optimized. They describe this split and can overfit if used repeatedly to choose a threshold.</p>
        </div>
        {selection && (
          <div className="space-y-2 rounded-lg border border-border p-3" role="status" aria-live="polite">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-semibold">
                {selection.kind === "bin" && selectedBin
                  ? `Rows in bin [${selectedBin.lower.toFixed(2)}, ${selectedBin.upper.toFixed(2)}${selectedBin.upper === 1 ? "]" : ")"} — ${selectedRows.length} of ${result.n_test}`
                  : `Rows in ${selection.kind === "cell" ? selection.cell : ""} at threshold ${thresholdValue.toFixed(2)} — ${selectedRows.length} of ${result.n_test}`}
              </h3>
              <button type="button" onClick={() => setSelection(null)} className="rounded border border-border px-1.5 py-0.5 text-[10px] hover:bg-secondary">Clear selection</button>
            </div>
            {selectedRows.length === 0 ? (
              <p className="text-[10px] text-muted-foreground">No holdout rows match this selection at the current threshold.</p>
            ) : (
              <div className="max-h-48 overflow-y-auto rounded border border-border">
                <table className="w-full text-[10px]">
                  <caption className="sr-only">Holdout rows linked to the current chart or threshold selection</caption>
                  <thead><tr><th scope="col" className="px-1 py-1 text-left">Row</th><th scope="col" className="px-1 py-1 text-right">Probability</th><th scope="col" className="px-1 py-1 text-right">Actual</th><th scope="col" className="px-1 py-1 text-right">At threshold</th></tr></thead>
                  <tbody>{selectedRows.slice(0, 25).map((row) => (
                    <tr key={row.index}>
                      <th scope="row" className="px-1 py-1 text-left font-medium">#{row.index + 1}</th>
                      <td className="px-1 py-1 text-right font-mono">{row.probability.toFixed(3)}</td>
                      <td className="px-1 py-1 text-right">{row.is_positive ? `class ${result.positive_class}` : "other class"}</td>
                      <td className="px-1 py-1 text-right">{row.probability >= thresholdValue ? "predicted positive" : "predicted negative"}</td>
                    </tr>
                  ))}</tbody>
                </table>
                {selectedRows.length > 25 && <p className="px-1 py-1 text-[10px] text-muted-foreground">Showing first 25 of {selectedRows.length} linked rows.</p>}
              </div>
            )}
          </div>
        )}
        <ul className="list-disc space-y-1 pl-4 text-[10px] text-muted-foreground">{result.limitations.map((limitation) => <li key={limitation}>{limitation}</li>)}</ul>
        <p className="text-[10px] text-muted-foreground">Computed by shared Python in Pyodide. Runtime: Pyodide {provenance?.pyodide_version ?? "loading"}, Python {provenance?.python_version ?? "loading"}, scikit-learn {provenance?.scikit_learn_version ?? "loading"}. Core wheel SHA-256: {provenance?.ml_core_sha256 ?? "unavailable"}.</p>
      </>}
    </section>
  );
}
