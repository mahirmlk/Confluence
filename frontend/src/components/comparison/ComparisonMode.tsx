"use client";

import React, { useState, useCallback, useEffect, useRef } from "react";
import { useAppStore, ALGORITHMS } from "@confluence/ui-core/store";
import { HeatmapCanvas } from "@/components/canvas/HeatmapCanvas";
import { ClusteringCanvas } from "@/components/canvas/ClusteringCanvas";
import { DimReductionCanvas } from "@/components/canvas/DimReductionCanvas";
import { OverlayCanvas } from "@/components/canvas/OverlayCanvas";
import { InteractiveCanvas, type Transform } from "@/components/canvas/InteractiveCanvas";
import {
  predictClassification,
  predictRegression,
  predictClustering,
  reduceDimensions,
  type PredictionResponse,
  type RegressionResponse,
  type ClusteringResponse,
  type DimReductionResponse,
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

export function ComparisonMode({ runLocalExperiment, cancelLocalExperiment }: ComparisonModeProps) {
  const { datasetName, hyperparameters, resolution, noise, nSamples } = useAppStore();
  const [slots, setSlots] = useState<ComparisonSlot[]>([
    { algorithm: "logistic-regression", family: "classification", result: null, loading: false },
    { algorithm: "knn", family: "classification", result: null, loading: false },
  ]);
  const [overlayMode, setOverlayMode] = useState(false);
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

  const fetchSlot = useCallback(async (index: number, execution: "local" | "server" = "local") => {
    const slot = slots[index];
    updateSlot(index, { loading: true, error: undefined, result: null, artifact: undefined, status: execution === "local" ? "Preparing local worker…" : "Using server route…" });
    try {
      const base = { algorithm: slot.algorithm, dataset_name: datasetName, hyperparameters, noise, n_samples: nSamples };
      let result: ComparisonSlot["result"] = null;
      let artifact: ComparisonArtifactContext | undefined;
      if (execution === "local") {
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
      } else {
        if (slot.family === "classification") result = await predictClassification({ ...base, resolution });
        else if (slot.family === "regression") result = await predictRegression({ ...base, resolution });
        else if (slot.family === "clustering") result = await predictClustering({ ...base, resolution });
        else result = await reduceDimensions({ ...base, n_components: 2 });
        updateSlot(index, { status: "Existing server route selected explicitly." });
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

  const runAll = useCallback(async (execution: "local" | "server") => {
    for (let i = 0; i < slots.length; i++) {
      await fetchSlot(i, execution);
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

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="text-lg font-semibold text-foreground">Comparison Mode</h2>
        <div className="flex flex-wrap gap-2 ml-auto">
          <button
            onClick={() => setSyncZoom(!syncZoom)}
            className={`px-3 py-1.5 rounded-md text-xs font-medium border transition-colors ${
              syncZoom ? "bg-primary text-primary-foreground border-primary" : "border-border text-foreground hover:bg-accent"
            }`}
          >
            {syncZoom ? "Sync On" : "Sync Off"}
          </button>
          <button
            onClick={() => setOverlayMode(!overlayMode)}
            className={`px-3 py-1.5 rounded-md text-xs font-medium border transition-colors ${
              overlayMode ? "bg-primary text-primary-foreground border-primary" : "border-border text-foreground hover:bg-accent"
            }`}
          >
            {overlayMode ? "Overlay On" : "Overlay Off"}
          </button>
          <button
            onClick={() => void runAll("local")}
            disabled={slots.some((slot) => slot.loading)}
            className="px-3 py-1.5 rounded-md text-xs font-medium bg-primary text-primary-foreground hover:bg-primary/90 transition-colors"
          >
            Run All Locally
          </button>
          <button
            onClick={() => void runAll("server")}
            disabled={slots.some((slot) => slot.loading)}
            className="px-3 py-1.5 rounded-md text-xs font-medium border border-border text-foreground hover:bg-accent transition-colors"
          >
            Use Server for All
          </button>
          {slots.length < 4 && (
            <button
              onClick={addSlot}
              className="px-3 py-1.5 rounded-md text-xs font-medium border border-border text-foreground hover:bg-accent"
            >
              + Add Model
            </button>
          )}
        </div>
      </div>

      {showOverlay && (
        <div className="flex justify-center overflow-x-auto">
          <div className="space-y-2 max-w-full">
            <div className="text-xs text-center text-muted-foreground px-2">
              Blue = {ALGORITHMS.find(a => a.name === slots[0].algorithm)?.label ?? slots[0].algorithm} &nbsp;|&nbsp;
              Red = {ALGORITHMS.find(a => a.name === slots[1].algorithm)?.label ?? slots[1].algorithm}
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
                  <span className="text-xs font-medium text-foreground">{algoConfig?.label ?? slot.algorithm}</span>
                  <div className="flex items-center gap-2">
                    {slot.artifact && <button type="button" onClick={() => void exportSlot(index)} className="text-[10px] text-muted-foreground underline">Export run JSON</button>}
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
                    className="flex-1 rounded border border-border bg-background px-1 py-0.5 max-md:min-h-[44px] max-md:text-[16px] text-[10px] text-foreground"
                  >
                    {families.map((f) => (
                      <option key={f.value} value={f.value}>{f.label}</option>
                    ))}
                  </select>
                  <select
                    value={slot.algorithm}
                    onChange={(e) => updateSlot(index, { algorithm: e.target.value, result: null, artifact: undefined, status: undefined })}
                    disabled={slot.loading}
                    className="flex-1 rounded border border-border bg-background px-1 py-0.5 max-md:min-h-[44px] max-md:text-[16px] text-[10px] text-foreground"
                  >
                    {filteredAlgos.map((a) => (
                      <option key={a.name} value={a.name}>{a.label}</option>
                    ))}
                  </select>
                  <button
                    onClick={() => fetchSlot(index)}
                    disabled={slot.loading}
                    className="px-2 py-0.5 max-md:px-3 max-md:py-2 max-md:min-h-[44px] max-md:flex-1 rounded bg-primary text-primary-foreground text-[10px] max-md:text-[12px] disabled:opacity-50"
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
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
