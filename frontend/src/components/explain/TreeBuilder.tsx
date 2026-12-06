"use client";

import React, { useState, useCallback, useRef, useEffect } from "react";
import { TreeVisualization } from "./TreeVisualization";
import { WS_URL } from "@/lib/config";
import { LocalMlWorkerClient, type LocalTrainingPlaygroundRequest, type LocalTrainingPlaygroundResult } from "@/lib/compute/local-ml";
import { PyodideRunCoordinator } from "@/lib/compute/pyodide-run-coordinator";
import type { ComputeEstimate } from "@/lib/compute/experiment-engine";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";

interface TreeStep {
  type: string;
  depth: number;
  max_depth: number;
  tree: Record<string, unknown>;
  grid: number[][];
  grid_bounds: { x_min: number; x_max: number; y_min: number; y_max: number };
  metrics: { train_accuracy: number; n_leaves: number; n_nodes: number };
  grid_kind?: "probability" | "predicted-class";
  class_count?: number;
}

interface TreeBuilderProps {
  datasetName: string;
  hyperparameters: Record<string, number>;
  noise: number;
  nSamples: number;
  localFirstMode?: boolean;
}

export function TreeBuilder({ datasetName, hyperparameters, noise, nSamples, localFirstMode = false }: TreeBuilderProps) {
  const [steps, setSteps] = useState<TreeStep[]>([]);
  const [currentStep, setCurrentStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [connected, setConnected] = useState(false);
  const [localRunning, setLocalRunning] = useState(false);
  const [localMessage, setLocalMessage] = useState("");
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [error, setError] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const localClientRef = useRef<LocalMlWorkerClient | null>(null);
  const localCoordinatorRef = useRef<PyodideRunCoordinator | null>(null);
  const localRequestRef = useRef<string | null>(null);
  const localConfigKey = JSON.stringify([datasetName, hyperparameters, noise, nSamples]);
  const localConfigKeyRef = useRef(localConfigKey);
  const localResultConfigKeyRef = useRef<string | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const playTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    if (localConfigKeyRef.current === localConfigKey) return;
    localConfigKeyRef.current = localConfigKey;
    const staleRequest = localRequestRef.current;
    if (staleRequest !== null) void localCoordinatorRef.current?.cancel(staleRequest);
    localRequestRef.current = null;
    setLocalRunning(false);
    setComputeEstimate(null);
    if (staleRequest !== null || localResultConfigKeyRef.current !== null) {
      setSteps([]);
      setCurrentStep(0);
      setLocalMessage("Configuration changed. Build the tree again to inspect its current fitted depths.");
    }
    localResultConfigKeyRef.current = null;
  }, [localConfigKey]);

  const connect = useCallback(() => {
    if (localRequestRef.current !== null) void localCoordinatorRef.current?.cancel(localRequestRef.current);
    localRequestRef.current = null;
    setLocalRunning(false);
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    const wsUrl = `${WS_URL}/ws/tree-build`;
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => {
      setConnected(true);
      setError(null);
      ws.send(JSON.stringify({
        dataset_name: datasetName,
        hyperparameters,
        max_depth: 5,
        noise,
        n_samples: nSamples,
      }));
    };

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      if (data.type === "step") {
        setSteps((prev) => [...prev, data]);
      } else if (data.type === "done") {
        setConnected(false);
      } else if (data.type === "error") {
        setError(data.message);
        setConnected(false);
      }
    };

    ws.onerror = () => {
      setError("Connection failed");
      setConnected(false);
    };

    ws.onclose = () => setConnected(false);
  }, [datasetName, hyperparameters, noise, nSamples]);

  const startBuild = () => {
    localResultConfigKeyRef.current = null;
    setComputeEstimate(null);
    setSteps([]);
    setCurrentStep(0);
    connect();
  };

  const startLocalBuild = async () => {
    const supported = new Set(["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"]);
    if (!supported.has(datasetName) || nSamples < 20 || nSamples > 250) {
      setError("Local tree playback supports the nine seeded synthetic datasets with 20–250 rows. Choose the explicit server fallback for this configuration.");
      return;
    }
    wsRef.current?.close();
    setConnected(false);
    setSteps([]);
    setCurrentStep(0);
    setPlaying(false);
    setError(null);
    setLocalMessage("Starting local Pyodide worker…");
    setLocalRunning(true);
    let requestId: number | string | null = null;
    try {
      const client = localClientRef.current ?? (localClientRef.current = new LocalMlWorkerClient());
      const coordinator = localCoordinatorRef.current ?? (localCoordinatorRef.current = new PyodideRunCoordinator(client));
      const request: LocalTrainingPlaygroundRequest = {
        operation: "training-playground", algorithm: "decision-tree",
        dataset_name: datasetName as LocalTrainingPlaygroundRequest["dataset_name"],
        hyperparameters: { max_depth: 5 }, noise, n_samples: nSamples, resolution: 40,
      };
      const run = coordinator.start<LocalTrainingPlaygroundResult>(request as unknown as Record<string, unknown>, setLocalMessage, undefined, setComputeEstimate);
      requestId = run.requestId;
      localRequestRef.current = requestId;
      const output = await run.promise;
      if (localRequestRef.current !== requestId) return;
      if (!Array.isArray(output.result.frames) || output.result.frames.length !== 5) {
        throw new Error("The local worker did not return all five tree-depth states.");
      }
      const nextSteps: TreeStep[] = output.result.frames.map((frame) => {
        if (!frame.tree || !frame.grid_bounds || frame.depth === undefined || frame.max_depth === undefined
          || frame.train_accuracy === undefined || frame.n_leaves === undefined || frame.n_nodes === undefined
          || !Array.isArray(frame.grid) || frame.grid.length !== output.result.resolution
          || frame.grid.some((row) => row.length !== output.result.resolution || row.some((value) => !Number.isFinite(value)))) {
          throw new Error("The local worker returned an incomplete fitted-tree frame.");
        }
        return {
          type: "step", depth: frame.depth, max_depth: frame.max_depth,
          tree: frame.tree, grid: frame.grid, grid_bounds: frame.grid_bounds,
          grid_kind: frame.grid_kind, class_count: frame.class_count,
          metrics: { train_accuracy: frame.train_accuracy, n_leaves: frame.n_leaves, n_nodes: frame.n_nodes },
        };
      });
      setSteps(nextSteps);
      setCurrentStep(0);
      localResultConfigKeyRef.current = localConfigKey;
      setLocalMessage(`Computed five fitted tree depths locally · ${datasetName} · ${nSamples} rows · seed ${output.provenance.seed} · Pyodide ${output.provenance.pyodide_version} · scikit-learn ${output.provenance.scikit_learn_version}.`);
    } catch (cause) {
      if (!(cause instanceof DOMException && cause.name === "AbortError")) setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      if (localRequestRef.current === requestId) {
        localRequestRef.current = null;
        setLocalRunning(false);
      }
    }
  };

  const cancelLocalBuild = () => {
    if (localRequestRef.current !== null) void localCoordinatorRef.current?.cancel(localRequestRef.current);
    localRequestRef.current = null;
    setLocalRunning(false);
    setLocalMessage("Local computation canceled.");
  };

  const stepForward = () => {
    setCurrentStep((prev) => Math.min(prev + 1, steps.length - 1));
  };

  const stepBack = () => {
    setCurrentStep((prev) => Math.max(prev - 1, 0));
  };

  const togglePlay = () => {
    if (playing) {
      if (playTimerRef.current) clearInterval(playTimerRef.current);
      setPlaying(false);
    } else {
      setPlaying(true);
      playTimerRef.current = setInterval(() => {
        setCurrentStep((prev) => {
          if (prev >= steps.length - 1) {
            if (playTimerRef.current) clearInterval(playTimerRef.current);
            setPlaying(false);
            return prev;
          }
          return prev + 1;
        });
      }, 800);
    }
  };

  useEffect(() => {
    return () => {
      if (playTimerRef.current) clearInterval(playTimerRef.current);
      if (wsRef.current) wsRef.current.close();
      if (localRequestRef.current !== null) void localCoordinatorRef.current?.cancel(localRequestRef.current);
      localClientRef.current?.dispose();
    };
  }, []);

  // Draw grid on canvas
  useEffect(() => {
    if (!canvasRef.current || steps.length === 0) return;
    const step = steps[currentStep];
    if (!step) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    const { grid } = step;
    const rows = grid.length;
    const cols = grid[0]?.length || 0;

    const imageData = ctx.createImageData(cols, rows);
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        const val = grid[i][j];
        const idx = (i * cols + j) * 4;
        if (step.grid_kind === "predicted-class" && Number.isInteger(val) && val >= 0) {
          const colors = [[59, 130, 246], [239, 68, 68], [34, 197, 94], [168, 85, 247], [245, 158, 11], [20, 184, 166], [236, 72, 153], [100, 116, 139]];
          const color = colors[val % colors.length];
          imageData.data[idx] = color[0];
          imageData.data[idx + 1] = color[1];
          imageData.data[idx + 2] = color[2];
          imageData.data[idx + 3] = 240;
        } else if (val > 0.5) {
          imageData.data[idx] = 59;
          imageData.data[idx + 1] = 130;
          imageData.data[idx + 2] = 246;
          imageData.data[idx + 3] = Math.round((val - 0.5) * 200 + 55);
        } else {
          imageData.data[idx] = 239;
          imageData.data[idx + 1] = 68;
          imageData.data[idx + 2] = 68;
          imageData.data[idx + 3] = Math.round((0.5 - val) * 200 + 55);
        }
      }
    }

    ctx.putImageData(imageData, 0, 0);
    ctx.drawImage(canvas, 0, 0, cols, rows, 0, 0, w, h);
  }, [steps, currentStep]);

  const stepData = steps[currentStep];

  return (
    <div className="space-y-4">
      <h3 className="text-sm font-medium text-foreground">Step-by-Step Tree Builder</h3>

      {/* Controls */}
      <div className="flex items-center gap-2">
        <button
          onClick={() => localFirstMode ? void startLocalBuild() : startBuild()}
          disabled={connected || localRunning}
          className="px-3 py-1.5 rounded-md bg-primary text-primary-foreground text-xs font-medium hover:bg-primary/90 disabled:opacity-50 transition-colors"
        >
          {connected || localRunning ? localRunning ? "Computing locally…" : "Building..." : "Build Tree"}
        </button>
        {localFirstMode && <button onClick={startBuild} disabled={connected || localRunning} className="px-3 py-1.5 rounded-md border border-border text-xs">Use server fallback</button>}
        {localRunning && <button onClick={cancelLocalBuild} className="px-3 py-1.5 rounded-md border border-border text-xs">Cancel local run</button>}
        {localMessage && <span className="text-xs text-muted-foreground" role="status">{localMessage}</span>}
        {steps.length > 0 && (
          <>
            <button onClick={stepBack} disabled={currentStep === 0} className="px-2 py-1 rounded border border-border text-xs disabled:opacity-50">◀</button>
            <button onClick={togglePlay} className="px-2 py-1 rounded border border-border text-xs">{playing ? "⏸" : "▶"}</button>
            <button onClick={stepForward} disabled={currentStep >= steps.length - 1} className="px-2 py-1 rounded border border-border text-xs disabled:opacity-50">▶</button>
            <span className="text-xs text-muted-foreground font-mono">
              Depth {stepData?.depth || 0}/{stepData?.max_depth || 0}
            </span>
          </>
        )}
      </div>
      {computeEstimate && <ComputeEstimateNote estimate={computeEstimate} />}

      {error && <div className="text-xs text-red-500">{error}</div>}

      {stepData && (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          {/* Tree Diagram */}
          <div className="border border-border rounded-lg p-3">
            <div className="text-[10px] text-muted-foreground mb-2">Tree Structure</div>
            <TreeVisualization tree={stepData.tree as Record<string, unknown>} />
          </div>

          {/* Decision Boundary */}
          <div className="border border-border rounded-lg p-3">
            <div className="text-[10px] text-muted-foreground mb-2">Decision Boundary</div>
            <canvas
              ref={canvasRef}
              width={200}
              height={200}
              className="w-full aspect-square rounded"
              role="img"
              aria-label={`Decision surface at tree depth ${stepData.depth}; grid ${stepData.grid.length} by ${stepData.grid[0]?.length ?? 0}`}
            />
            <p className="mt-2 text-[10px] text-muted-foreground">
              {stepData.grid_kind === "predicted-class"
                ? `Colors show predicted class IDs from 0 to ${(stepData.class_count ?? 1) - 1}.`
                : "Color intensity shows the fitted model’s probability for class 1; the midpoint is the 0.5 decision boundary."} Grid axes span Feature 1 [{stepData.grid_bounds.x_min.toFixed(2)}, {stepData.grid_bounds.x_max.toFixed(2)}] and Feature 2 [{stepData.grid_bounds.y_min.toFixed(2)}, {stepData.grid_bounds.y_max.toFixed(2)}].
            </p>
          </div>
        </div>
      )}

      {/* Metrics */}
      {stepData && (
        <div className="flex gap-4 text-xs">
          <div className="px-2 py-1 rounded bg-muted">
            <span className="text-muted-foreground">Training accuracy (resubstitution): </span>
            <span className="font-mono font-semibold">{(stepData.metrics.train_accuracy * 100).toFixed(1)}%</span>
          </div>
          <div className="px-2 py-1 rounded bg-muted">
            <span className="text-muted-foreground">Leaves: </span>
            <span className="font-mono font-semibold">{stepData.metrics.n_leaves}</span>
          </div>
          <div className="px-2 py-1 rounded bg-muted">
            <span className="text-muted-foreground">Nodes: </span>
            <span className="font-mono font-semibold">{stepData.metrics.n_nodes}</span>
          </div>
        </div>
      )}
    </div>
  );
}
