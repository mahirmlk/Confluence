"use client";

import React, { useState, useCallback, useEffect, useRef } from "react";
import { useAppStore, ALGORITHMS } from "@confluence/ui-core/store";
import { HeatmapCanvas } from "@/components/canvas/HeatmapCanvas";
import { ClusteringCanvas } from "@/components/canvas/ClusteringCanvas";
import { DimReductionCanvas } from "@/components/canvas/DimReductionCanvas";
import { OverlayCanvas } from "@/components/canvas/OverlayCanvas";
import { InteractiveCanvas, type Transform } from "@/components/canvas/InteractiveCanvas";
import type {
  PredictionResponse,
  RegressionResponse,
  ClusteringResponse,
  DimReductionResponse,
} from "@confluence/api-core/client";
import type { CoordinatedLocalRun } from "@confluence/compute-core/pyodide-run-coordinator";
import { localClassifierParameterKeys } from "@confluence/compute-core/local-classifier-capabilities";
import { createRunArtifactEnvelope, downloadRunArtifactJson } from "@confluence/schemas/run-artifact-envelope";

interface ComparisonArtifactContext {
  runId: string;
  createdAt: string;
  config: Record<string, unknown>;
  provenance: Record<string, unknown>;
  engineId: "PyodideEngine" | "ReplayEngine";
  executionMode: "live-local" | "recorded-replay";
}

interface ComparisonModeProps {
  runLocalExperiment: <T>(request: Record<string, unknown>, onProgress: (message: string) => void) => CoordinatedLocalRun<T>;
  cancelLocalExperiment: (runHandle: number | string | null) => void;
  /** Latest compatible Experiment run (design §6): slot A starts from it. */
  baselineAlgorithm?: string;
  baselineFamily?: string;
}

type SlotConfig = Record<string, unknown>;

function slotConfigOf(slot: ComparisonSlot): SlotConfig | null {
  return slot.artifact?.config ?? null;
}

/** Fields that must match before two slots may be compared numerically. */
const COMPARISON_MATCH_FIELDS = ["operation", "dataset_name", "noise", "n_samples", "resolution"] as const;

function configDifferences(a: SlotConfig, b: SlotConfig): string[] {
  return COMPARISON_MATCH_FIELDS.filter((field) => JSON.stringify(a[field]) !== JSON.stringify(b[field]));
}

function pointsIdentical(a: PredictionResponse, b: PredictionResponse): boolean {
  if (a.points.X.length !== b.points.X.length) return false;
  return a.points.X.every((point, i) =>
    point.length === b.points.X[i]?.length
    && point.every((value, j) => value === b.points.X[i][j])
    && a.points.y[i] === b.points.y[i],
  );
}

function predictedClassAt(result: PredictionResponse, point: number[]): number | null {
  const bounds = result.grid_bounds;
  const rows = result.grid.length;
  const cols = result.grid[0]?.length ?? 0;
  if (!bounds || cols === 0 || bounds.x_max === bounds.x_min || bounds.y_max === bounds.y_min) return null;
  const column = Math.max(0, Math.min(cols - 1, Math.floor(((point[0] - bounds.x_min) / (bounds.x_max - bounds.x_min)) * cols)));
  const rowFromBottom = Math.max(0, Math.min(rows - 1, Math.floor(((point[1] - bounds.y_min) / (bounds.y_max - bounds.y_min)) * rows)));
  const value = result.grid[rows - 1 - rowFromBottom]?.[column];
  if (typeof value !== "number" || !Number.isFinite(value)) return null;
  return result.contour_lines.length > 0 ? (value >= 0.5 ? 1 : 0) : Math.round(value);
}

interface ComparisonSlot {
  algorithm: string;
  family: string;
  result: PredictionResponse | RegressionResponse | ClusteringResponse | DimReductionResponse | null;
  loading: boolean;
  error?: string;
  runHandle?: number | string | null;
  status?: string;
  artifact?: ComparisonArtifactContext;
}

export function ComparisonMode({ runLocalExperiment, cancelLocalExperiment, baselineAlgorithm, baselineFamily }: ComparisonModeProps) {
  const { datasetName, hyperparameters, resolution, noise, nSamples } = useAppStore();
  const [slots, setSlots] = useState<ComparisonSlot[]>(() => {
    const baselineValid = baselineAlgorithm
      && ALGORITHMS.some((a) => a.name === baselineAlgorithm && (!baselineFamily || a.family === baselineFamily));
    return [
      {
        algorithm: baselineValid ? baselineAlgorithm : "logistic-regression",
        family: baselineValid && baselineFamily ? baselineFamily : "classification",
        result: null,
        loading: false,
      },
      { algorithm: "knn", family: "classification", result: null, loading: false },
    ];
  });
  const [overlayMode, setOverlayMode] = useState(false);
  const [pinnedBaselineIndex, setPinnedBaselineIndex] = useState<number | null>(null);
  const [syncZoom, setSyncZoom] = useState(true);
  const [transform, setTransform] = useState<Transform>({ offsetX: 0, offsetY: 0, scale: 1 });
  const activeRuns = useRef(new Set<number | string>());
  useEffect(() => () => {
    for (const runHandle of activeRuns.current) cancelLocalExperiment(runHandle);
    activeRuns.current.clear();
  }, [cancelLocalExperiment]);

  const updateSlot = useCallback((index: number, updates: Partial<ComparisonSlot>) => {
    setSlots((prev) => prev.map((s, i) => (i === index ? { ...s, ...updates } : s)));
  }, []);

  const fetchSlot = useCallback(async (index: number) => {
    const slot = slots[index];
    updateSlot(index, { loading: true, error: undefined, result: null, artifact: undefined, status: "Preparing local worker…" });
    try {
      let result: ComparisonSlot["result"] = null;
      let artifact: ComparisonArtifactContext | undefined;
      {
        const pickParameters = (keys: readonly string[]) => Object.fromEntries(keys
          .map((key) => [key, hyperparameters[key]])
          .filter((entry): entry is [string, number] => typeof entry[1] === "number"));
        const regressionKeys: Record<string, string[]> = {
          ridge: ["alpha"], lasso: ["alpha"], "elastic-net": ["alpha", "l1_ratio"],
          "gaussian-process-regressor": ["alpha"], "mlp-regressor": ["hidden_layer_sizes"],
          "svr-linear": ["C"], "svr-rbf": ["C"], "svr-poly": ["C", "degree"],
          "decision-tree-regressor": ["max_depth"], "knn-regressor": ["n_neighbors"],
          "random-forest-regressor": ["n_estimators"], "gradient-boosting-regressor": ["n_estimators"],
        };
        const clusterKeys = slot.algorithm === "dbscan" ? ["eps", "min_samples"] : ["n_clusters"];
        const request = slot.family === "classification"
          ? { operation: "synthetic-classification", algorithm: slot.algorithm, dataset_name: datasetName, hyperparameters: pickParameters(localClassifierParameterKeys(slot.algorithm) ?? []), noise, n_samples: nSamples, resolution }
          : slot.family === "regression"
            ? { operation: "regression", algorithm: slot.algorithm, dataset_name: datasetName, hyperparameters: pickParameters(regressionKeys[slot.algorithm] ?? []), noise: datasetName === "sine" ? noise : 0, n_samples: nSamples, resolution }
            : slot.family === "clustering"
              ? { operation: "clustering", algorithm: slot.algorithm, dataset_name: "blobs", hyperparameters: pickParameters(clusterKeys), noise, n_samples: nSamples, resolution }
              : { operation: "dim-reduction", algorithm: slot.algorithm, dataset_name: datasetName, hyperparameters: pickParameters(["perplexity", "n_neighbors"]), noise, n_samples: nSamples, n_components: 2 };
        const run = runLocalExperiment<ComparisonSlot["result"]>(request as unknown as Record<string, unknown>, (status) => updateSlot(index, { status }));
        activeRuns.current.add(run.requestId);
        updateSlot(index, { runHandle: run.requestId });
        try {
          const output = await run.promise;
          result = output.result;
          artifact = {
            runId: run.requestId,
            createdAt: new Date().toISOString(),
            config: { ...request },
            provenance: output.artifactProvenance,
            engineId: output.engineId,
            executionMode: output.executionMode,
          };
          updateSlot(index, { status: output.executionMode === "recorded-replay"
            ? `Replay of ${output.artifactProvenance.source_run_id} · original seed ${output.provenance.seed} · no fit ran.`
            : `Local Pyodide · seed ${output.provenance.seed}` });
        } finally {
          activeRuns.current.delete(run.requestId);
        }
      }
      updateSlot(index, { result, loading: false, runHandle: null, artifact });
    } catch (cause) {
      updateSlot(index, {
        loading: false,
        runHandle: null,
        error: cause instanceof DOMException && cause.name === "AbortError" ? undefined : cause instanceof Error ? cause.message : "This comparison did not complete.",
        status: cause instanceof DOMException && cause.name === "AbortError" ? "Local run canceled; no result was saved." : undefined,
      });
    }
  }, [slots, datasetName, hyperparameters, resolution, noise, nSamples, runLocalExperiment, updateSlot]);

  const exportSlot = useCallback(async (index: number) => {
    const slot = slots[index];
    if (!slot?.artifact || !slot.result) return;
    try {
      const context = slot.artifact;
      const envelope = await createRunArtifactEnvelope({
        run_id: context.runId,
        module_id: "classical-ml-workspace",
        execution_mode: context.executionMode,
        created_at: context.createdAt,
        engine_id: context.engineId,
        config_field: "config",
        provenance: context.provenance,
        payload: { config: context.config, result: slot.result },
      });
      downloadRunArtifactJson(`confluence-comparison-${slot.algorithm}-${context.runId}.json`, envelope);
      updateSlot(index, { status: context.executionMode === "recorded-replay"
        ? "Checksummed comparison replay artifact downloaded with source-run provenance."
        : "Checksummed local comparison artifact downloaded with exact configuration and worker provenance." });
    } catch (cause) {
      updateSlot(index, { error: cause instanceof Error ? cause.message : "The comparison artifact could not be exported." });
    }
  }, [slots, updateSlot]);

  const runAll = useCallback(async () => {
    for (let i = 0; i < slots.length; i++) {
      await fetchSlot(i);
    }
  }, [slots.length, fetchSlot]);

  const addSlot = () => {
    if (slots.length < 4) {
      setSlots((prev) => [
        ...prev,
        { algorithm: "decision-tree", family: "classification", result: null, loading: false },
      ]);
    }
  };

  const removeSlot = (index: number) => {
    if (slots.length > 1) {
      setSlots((prev) => prev.filter((_, i) => i !== index));
      setPinnedBaselineIndex((pin) => (pin === null ? null : pin === index ? null : pin > index ? pin - 1 : pin));
    }
  };

  const isClassification = (r: unknown): r is PredictionResponse =>
    r !== null && "grid" in (r as Record<string, unknown>) && "contour_lines" in (r as Record<string, unknown>);

  const isRegression = (r: unknown): r is RegressionResponse =>
    r !== null && "uncertainty_grid" in (r as Record<string, unknown>);

  const isClustering = (r: unknown): r is ClusteringResponse =>
    r !== null && "label_grid" in (r as Record<string, unknown>);

  const isDimReduction = (r: unknown): r is DimReductionResponse =>
    r !== null && "embedding" in (r as Record<string, unknown>);

  const showOverlay = overlayMode && slots.length >= 2 && slots[0].result && slots[1].result &&
    isClassification(slots[0].result) && isClassification(slots[1].result);

  // Compatibility gate (§6): a disagreement count is shown only when both
  // slots ran the same task/data/rows at the same resolution and plotted
  // identical rows in identical order. Performance deltas are never claimed
  // here — slots carry no common held-out evaluation.
  const baselineIndex = pinnedBaselineIndex !== null && slots[pinnedBaselineIndex] ? pinnedBaselineIndex : 0;
  const candidateIndex = slots.findIndex((_, i) => i !== baselineIndex);
  const firstSlot = slots[baselineIndex];
  const secondSlot = candidateIndex >= 0 ? slots[candidateIndex] : undefined;
  const firstConfig = firstSlot ? slotConfigOf(firstSlot) : null;
  const secondConfig = secondSlot ? slotConfigOf(secondSlot) : null;
  const configDiffs = firstConfig && secondConfig ? configDifferences(firstConfig, secondConfig) : [];
  const bothClassification = Boolean(
    firstSlot && secondSlot
    && firstSlot.result && secondSlot.result
    && isClassification(firstSlot.result) && isClassification(secondSlot.result),
  );
  const rowsIdentical = bothClassification && firstSlot && secondSlot
    ? pointsIdentical(firstSlot.result as PredictionResponse, secondSlot.result as PredictionResponse)
    : false;
  const pairCompatible = Boolean(firstConfig && secondConfig && configDiffs.length === 0 && rowsIdentical);
  const disagreement = (() => {
    if (!pairCompatible || !bothClassification || !firstSlot || !secondSlot) return null;
    const a = firstSlot.result as PredictionResponse;
    const b = secondSlot.result as PredictionResponse;
    if (a.grid.length !== b.grid.length || (a.grid[0]?.length ?? 0) !== (b.grid[0]?.length ?? 0)) return null;
    const predict = (result: PredictionResponse, value: number) =>
      result.contour_lines.length > 0 ? (value >= 0.5 ? 1 : 0) : Math.round(value);
    let cells = 0;
    let totalCells = 0;
    a.grid.forEach((row, r) => {
      row.forEach((value, c) => {
        if (predict(a, value) !== predict(b, b.grid[r][c])) cells += 1;
        totalCells += 1;
      });
    });
    let rows = 0;
    a.points.X.forEach((point, i) => {
      const pa = predictedClassAt(a, point);
      const pb = predictedClassAt(b, point);
      if (pa !== null && pb !== null && pa !== pb) rows += 1;
      return i;
    });
    return { cells, totalCells, rows, totalRows: a.points.y.length };
  })();
  const tasksDiffer = Boolean(firstSlot && secondSlot && firstSlot.family !== secondSlot.family);
  const alignTasksToFirst = () => {
    if (!firstSlot) return;
    const family = firstSlot.family;
    setSlots((prev) => prev.map((slot) => {
      const valid = ALGORITHMS.some((a) => a.name === slot.algorithm && a.family === family);
      const fallback = ALGORITHMS.find((a) => a.family === family)?.name ?? slot.algorithm;
      return { ...slot, family, algorithm: valid ? slot.algorithm : fallback, result: null, artifact: undefined, status: undefined };
    }));
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-2">
        <div>
          <h2 className="text-xl font-semibold text-foreground">Comparison Mode</h2>
          <p className="mt-1 max-w-2xl text-sm leading-relaxed text-muted-foreground">Run models under the same dataset and settings, pin a baseline, and inspect where their predictions disagree. Disagreement is reported only for matched configurations.</p>
        </div>
        <div className="flex flex-wrap gap-2 ml-auto">
          <button
            onClick={() => setSyncZoom(!syncZoom)}
            className={`inline-flex min-h-11 items-center px-3 py-1.5 rounded-md text-sm font-medium border transition-colors ${
              syncZoom ? "bg-primary text-primary-foreground border-primary" : "border-border text-foreground hover:bg-accent"
            }`}
          >
            {syncZoom ? "Sync On" : "Sync Off"}
          </button>
          <button
            onClick={() => setOverlayMode(!overlayMode)}
            className={`inline-flex min-h-11 items-center px-3 py-1.5 rounded-md text-sm font-medium border transition-colors ${
              overlayMode ? "bg-primary text-primary-foreground border-primary" : "border-border text-foreground hover:bg-accent"
            }`}
          >
            {overlayMode ? "Overlay On" : "Overlay Off"}
          </button>
          <button
            onClick={() => void runAll()}
            disabled={slots.some((slot) => slot.loading)}
            className="inline-flex min-h-11 items-center px-4 py-1.5 rounded-md text-sm font-semibold bg-primary text-primary-foreground hover:bg-primary/90 transition-colors"
          >
            Run All Locally
          </button>
          {slots.length < 4 && (
            <button
              onClick={addSlot}
              className="inline-flex min-h-11 items-center px-3 py-1.5 rounded-md text-sm font-medium border border-border text-foreground hover:bg-accent transition-colors"
            >
              + Add Model
            </button>
          )}
        </div>
      </div>

      <section aria-labelledby="compare-compatibility-title" className="rounded-lg border border-border bg-card p-3 text-xs leading-5">
        <h3 id="compare-compatibility-title" className="text-sm font-semibold text-foreground">Compatibility check</h3>
        {baselineAlgorithm && (
          <p className="mt-1 text-muted-foreground">
            Slot A starts from your latest Experiment run ({ALGORITHMS.find((a) => a.name === baselineAlgorithm)?.label ?? baselineAlgorithm}). A second slot runs only when you press its Run or Run All Locally.
          </p>
        )}
        {firstConfig && secondConfig ? (
          pairCompatible ? (
            <p className="mt-1" role="status">
              Matched pair: same task, dataset, noise, sample count, resolution and plotted rows.
              {disagreement ? (
                <> The models disagree on <strong>{disagreement.rows} of {disagreement.totalRows} displayed rows</strong> and {disagreement.cells} of {disagreement.totalCells} surface cells. Disagreement is not a performance delta — no common held-out evaluation is claimed here.</>
              ) : (
                <> No numeric disagreement is available for this pair.</>
              )}
            </p>
          ) : (
            <div className="mt-1 space-y-2">
              <p role="status">
                These runs are independent, so no disagreement count or performance delta is shown.
                {configDiffs.length > 0 ? <> Differing settings: {configDiffs.join(", ")}.</> : null}
                {!rowsIdentical && bothClassification ? <> Plotted rows differ in identity, order or values.</> : null}
                {tasksDiffer ? <> The slots use different tasks.</> : null}
              </p>
              <div className="flex flex-wrap gap-2">
                {tasksDiffer && (
                  <button type="button" onClick={alignTasksToFirst} className="min-h-11 rounded-md border border-border px-3 py-1.5 font-medium transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
                    Align tasks to slot A
                  </button>
                )}
                {!tasksDiffer && (
                  <button
                    type="button"
                    disabled={slots.some((slot) => slot.loading)}
                    onClick={() => void runAll()}
                    className="min-h-11 rounded-md bg-primary px-3 py-1.5 font-medium text-primary-foreground transition-colors duration-150 hover:bg-primary/90 disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    Run matched pair with current shared settings
                  </button>
                )}
              </div>
              <p className="text-muted-foreground">A matched rerun refits every slot against the same current dataset, noise, samples and resolution, then re-checks row identity before comparing.</p>
            </div>
          )
        ) : (
          <p className="mt-1 text-muted-foreground" role="status">
            Run both slots to check compatibility. Until then, each plot stands alone and no winner is selected from plot shape.
          </p>
        )}
      </section>

      {showOverlay && (
        <div className="flex justify-center overflow-x-auto">
          <div className="space-y-2 max-w-full">
            <div className="text-xs text-center text-muted-foreground px-2">
              Overlay: {ALGORITHMS.find(a => a.name === slots[0].algorithm)?.label ?? slots[0].algorithm} vs {ALGORITHMS.find(a => a.name === slots[1].algorithm)?.label ?? slots[1].algorithm} — see each slot panel for its class key.
            </div>
            <OverlayCanvas
              grid1={(slots[0].result as PredictionResponse).grid}
              grid2={(slots[1].result as PredictionResponse).grid}
              contourLines1={(slots[0].result as PredictionResponse).contour_lines}
              contourLines2={(slots[1].result as PredictionResponse).contour_lines}
              width={500}
              height={500}
            />
          </div>
        </div>
      )}

      {!showOverlay && (
        <div className={`grid gap-4 grid-cols-1 sm:grid-cols-2`}>
          {slots.map((slot, index) => {
            const algoConfig = ALGORITHMS.find((a) => a.name === slot.algorithm);
            const families: Array<{ value: string; label: string }> = [
              { value: "classification", label: "Classification" },
              { value: "regression", label: "Regression" },
              { value: "clustering", label: "Clustering" },
              { value: "dim-reduction", label: "Dim. Reduction" },
            ];
            const filteredAlgos = ALGORITHMS.filter((a) => a.family === slot.family);
            const slotConfig = slotConfigOf(slot);
            const slotParamSummary = slotConfig && typeof slotConfig.hyperparameters === "object" && slotConfig.hyperparameters !== null
              ? Object.entries(slotConfig.hyperparameters as Record<string, unknown>).map(([k, v]) => `${k}=${String(v)}`).join(", ")
              : "";

            const renderCanvas = () => {
              const size = 300;
              if (slot.result && isClassification(slot.result)) {
                return (
                  <HeatmapCanvas
                    grid={slot.result.grid}
                    contourLines={slot.result.contour_lines}
                    points={slot.result.points}
                    gridBounds={slot.result.grid_bounds}
                    width={size}
                    height={size}
                  />
                );
              }
              if (slot.result && isRegression(slot.result)) {
                return (
                  <HeatmapCanvas
                    grid={slot.result.grid}
                    points={slot.result.points}
                    gridBounds={slot.result.grid_bounds}
                    width={size}
                    height={size}
                  />
                );
              }
              if (slot.result && isClustering(slot.result)) {
                return (
                  <ClusteringCanvas
                    labelGrid={slot.result.label_grid}
                    points={slot.result.points}
                    sampleClusterLabels={Array.isArray(slot.result.metrics.sample_cluster_labels) ? slot.result.metrics.sample_cluster_labels as number[] : undefined}
                    gridBounds={slot.result.grid_bounds}
                    width={size}
                    height={size}
                  />
                );
              }
              if (slot.result && isDimReduction(slot.result)) {
                return (
                  <DimReductionCanvas
                    embedding={slot.result.embedding}
                    points={slot.result.points}
                    width={size}
                    height={size}
                    info={slot.result.info}
                  />
                );
              }
              return null;
            };

            const canvasContent = (
              <div className="aspect-square bg-secondary/20 rounded overflow-hidden flex items-center justify-center">
                {renderCanvas()}
                {!slot.result && !slot.loading && (
                  <span className="text-xs text-muted-foreground">Click Run</span>
                )}
              </div>
            );

            return (
              <div key={index} className="rounded-lg border border-border bg-card p-3 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold text-foreground">{algoConfig?.label ?? slot.algorithm}</span>
                    {index === baselineIndex && slots.length > 1 && (
                      <span className="rounded-full bg-accent-2/15 px-2 py-0.5 text-xs font-semibold text-accent-2">Baseline</span>
                    )}
                  </span>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      aria-pressed={pinnedBaselineIndex === index}
                      onClick={() => setPinnedBaselineIndex(pinnedBaselineIndex === index ? null : index)}
                      className="min-h-9 rounded-md px-2 text-xs font-medium text-muted-foreground underline underline-offset-2 transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                    >
                      {pinnedBaselineIndex === index ? "Unpin baseline" : "Pin as baseline"}
                    </button>
                    {slot.artifact && <button type="button" onClick={() => void exportSlot(index)} className="min-h-9 text-xs text-muted-foreground underline underline-offset-2">Export run JSON</button>}
                    <button
                      onClick={() => removeSlot(index)}
                      disabled={slot.loading}
                      aria-label={`Remove ${algoConfig?.label ?? slot.algorithm} comparison`}
                      className="text-xs text-muted-foreground hover:text-destructive"
                    >
                      x
                    </button>
                  </div>
                </div>
                <div className="flex gap-1 max-md:flex-wrap">
                  <select
                    value={slot.family}
                    onChange={(e) => updateSlot(index, { family: e.target.value, algorithm: "", result: null, artifact: undefined, status: undefined })}
                    disabled={slot.loading}
                    className="flex-1 min-h-11 rounded-lg border border-border bg-background px-2 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    {families.map((f) => (
                      <option key={f.value} value={f.value}>{f.label}</option>
                    ))}
                  </select>
                  <select
                    value={slot.algorithm}
                    onChange={(e) => updateSlot(index, { algorithm: e.target.value, result: null, artifact: undefined, status: undefined })}
                    disabled={slot.loading}
                    className="flex-1 min-h-11 rounded-lg border border-border bg-background px-2 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    {filteredAlgos.map((a) => (
                      <option key={a.name} value={a.name}>{a.label}</option>
                    ))}
                  </select>
                  <button
                    onClick={() => fetchSlot(index)}
                    disabled={slot.loading}
                    className="inline-flex min-h-11 items-center px-4 py-1.5 rounded-lg bg-primary text-primary-foreground text-sm font-medium max-md:flex-1 disabled:opacity-50 transition-colors hover:bg-primary/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    {slot.loading ? "Running…" : "Run locally"}
                  </button>
                  {slot.loading && slot.runHandle != null && <button onClick={() => { cancelLocalExperiment(slot.runHandle ?? null); activeRuns.current.delete(slot.runHandle!); updateSlot(index, { loading: false, runHandle: null, status: "Local run canceled; no result was saved." }); }} className="px-2 py-0.5 rounded border border-border text-[10px]">Cancel</button>}
                </div>
                {syncZoom ? (
                  <div className="max-w-full overflow-x-auto flex justify-center">
                    <InteractiveCanvas width={300} height={300} transform={transform} onTransformChange={setTransform}>
                      {() => canvasContent}
                    </InteractiveCanvas>
                  </div>
                ) : canvasContent}
                {slot.error && <p className="text-[10px] text-red-500" role="alert">{slot.error}</p>}
                {slot.status && <p className="text-[10px] text-muted-foreground" role="status">{slot.status}</p>}
                {slotConfig ? (
                  <p className="text-xs leading-relaxed text-muted-foreground">
                    <span className="font-medium text-foreground">Configuration:</span>{" "}
                    {String(slotConfig.dataset_name ?? datasetName)} · {String(slotConfig.n_samples ?? nSamples)} samples · noise {String(slotConfig.noise ?? noise)}
                    {slotConfig.resolution ? ` · grid ${String(slotConfig.resolution)}×${String(slotConfig.resolution)}` : ""}
                    {slotParamSummary ? ` · ${slotParamSummary}` : ""}
                  </p>
                ) : (
                  <p className="text-xs text-muted-foreground">Configuration will be recorded when this slot runs.</p>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
