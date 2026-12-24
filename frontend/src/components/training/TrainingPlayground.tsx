"use client";

import React, { useState, useRef, useEffect } from "react";
import { LocalMlWorkerClient, type LocalTrainingPlaygroundRequest, type LocalTrainingPlaygroundResult } from "@confluence/compute-core/local-ml";
import { PyodideRunCoordinator } from "@confluence/compute-core/pyodide-run-coordinator";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";

interface TrainingPlaygroundProps {
  algorithm: string;
  datasetName: string;
  hyperparameters: Record<string, number>;
  noise: number;
  nSamples: number;
  localFirstMode: boolean;
}

interface Frame {
  type: string;
  grid?: number[][];
  grid_kind?: "probability" | "predicted-class";
  class_count?: number;
  grid_bounds?: { x_min: number; x_max: number; y_min: number; y_max: number };
  loss?: number;
  loss_history?: number[];
  train_accuracy?: number;
  weights?: Record<string, unknown>;
  epoch?: number;
  total_epochs?: number;
  depth?: number;
  max_depth?: number;
  k?: number;
  max_k?: number;
  n_trees?: number;
  total_trees?: number;
  n_leaves?: number;
  n_nodes?: number;
  accuracy_history?: number[];
}

const LOCAL_DATASETS = new Set(["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"]);
const LOCAL_ALGORITHMS = new Set(["logistic-regression", "mlp", "decision-tree", "knn", "adaboost", "gradient-boosting", "random-forest"]);
const MIN_PLAYBACK_ROWS = 20;
const MAX_PLAYBACK_ROWS = 500;

function playbackReason(algorithm: string, datasetName: string, nSamples: number): string | null {
  if (!LOCAL_ALGORITHMS.has(algorithm)) {
    return `Live training playback does not support “${algorithm}”. Supported algorithms: logistic regression, MLP, decision tree, KNN, AdaBoost, gradient boosting, random forest. Choose one in the sidebar, then run again.`;
  }
  if (!LOCAL_DATASETS.has(datasetName)) {
    return `Live training playback needs a seeded synthetic dataset; “${datasetName}” is not one of the nine supported (blobs, blobs-3class, blobs-4class, moons, circles, spirals, xor, linearly-separable, checkerboard). Choose one in the sidebar.`;
  }
  if (!Number.isInteger(nSamples) || nSamples < MIN_PLAYBACK_ROWS) {
    return `Live training needs at least ${MIN_PLAYBACK_ROWS} rows; the workspace is set to ${nSamples}. Raise Samples in the sidebar, then run again.`;
  }
  return null;
}

function formatTick(value: number): string {
  return Number.parseFloat(value.toPrecision(3)).toString();
}

/** Marching-squares boundary segments at `level` for a node grid. */
function traceBoundary(
  ctx: CanvasRenderingContext2D,
  grid: number[][],
  level: number,
  plotX: number,
  plotY: number,
  plotW: number,
  plotH: number,
) {
  const rows = grid.length;
  const cols = grid[0]?.length ?? 0;
  if (rows < 2 || cols < 2) return;
  const px = (c: number) => plotX + (c / (cols - 1)) * plotW;
  const py = (r: number) => plotY + ((rows - 1 - r) / (rows - 1)) * plotH;
  const interp = (v0: number, v1: number) => {
    const t = (level - v0) / (v1 - v0 || 1e-12);
    return Math.max(0, Math.min(1, t));
  };
  const segments: Record<number, [number, number][]> = {
    1: [[3, 2]], 2: [[2, 1]], 3: [[3, 1]], 4: [[0, 1]], 5: [[0, 3], [2, 1]],
    6: [[0, 2]], 7: [[0, 3]], 8: [[0, 3]], 9: [[0, 2]], 10: [[0, 1], [3, 2]],
    11: [[0, 1]], 12: [[3, 1]], 13: [[2, 1]], 14: [[3, 2]],
  };
  ctx.beginPath();
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols - 1; c++) {
      const tl = grid[r][c];
      const tr = grid[r][c + 1];
      const br = grid[r + 1][c + 1];
      const bl = grid[r + 1][c];
      let code = 0;
      if (tl > level) code |= 8;
      if (tr > level) code |= 4;
      if (br > level) code |= 2;
      if (bl > level) code |= 1;
      const segs = segments[code];
      if (!segs) continue;
      const x0 = px(c);
      const x1 = px(c + 1);
      const yTop = py(r);
      const yBot = py(r + 1);
      const edges: [number, number][] = [
        [x0 + interp(tl, tr) * (x1 - x0), yTop],
        [x1, yTop + interp(tr, br) * (yBot - yTop)],
        [x0 + interp(bl, br) * (x1 - x0), yBot],
        [x0, yTop + interp(tl, bl) * (yBot - yTop)],
      ];
      for (const [a, b] of segs) {
        ctx.moveTo(edges[a][0], edges[a][1]);
        ctx.lineTo(edges[b][0], edges[b][1]);
      }
    }
  }
  ctx.stroke();
}
const CLASS_COLORS = [[59, 130, 246], [239, 68, 68], [34, 197, 94], [168, 85, 247], [245, 158, 11], [20, 184, 166], [236, 72, 153], [100, 116, 139], [132, 204, 22], [249, 115, 22]] as const;

export function TrainingPlayground({ algorithm, datasetName, hyperparameters, noise, nSamples }: TrainingPlaygroundProps) {
  const [frames, setFrames] = useState<Frame[]>([]);
  const [currentFrame, setCurrentFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [localRunning, setLocalRunning] = useState(false);
  const [localMessage, setLocalMessage] = useState("");
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [error, setError] = useState<string | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const lossCanvasRef = useRef<HTMLCanvasElement>(null);
  const localClientRef = useRef<LocalMlWorkerClient | null>(null);
  const localCoordinatorRef = useRef<PyodideRunCoordinator | null>(null);
  const localRequestRef = useRef<string | null>(null);
  const localConfigKey = JSON.stringify([algorithm, datasetName, hyperparameters, noise, nSamples]);
  const localConfigKeyRef = useRef(localConfigKey);
  const localResultConfigKeyRef = useRef<string | null>(null);
  const playTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    if (localConfigKeyRef.current === localConfigKey) return;
    localConfigKeyRef.current = localConfigKey;
    const staleRequest = localRequestRef.current;
    if (staleRequest !== null) void localCoordinatorRef.current?.cancel(staleRequest);
    localRequestRef.current = null;
    setLocalRunning(false);
    if (staleRequest !== null || localResultConfigKeyRef.current !== null) {
      setFrames([]);
      setCurrentFrame(0);
      setComputeEstimate(null);
      setLocalMessage("Configuration changed. Run the experiment again to inspect its current model states.");
    }
    localResultConfigKeyRef.current = null;
  }, [localConfigKey]);

  const startLocalTraining = async () => {
    const reason = playbackReason(algorithm, datasetName, nSamples);
    if (reason) {
      setError(reason);
      return;
    }
    const effectiveRows = Math.min(MAX_PLAYBACK_ROWS, nSamples);
    if (localRequestRef.current !== null) void localCoordinatorRef.current?.cancel(localRequestRef.current);
    setFrames([]);
    setCurrentFrame(0);
    setError(null);
    setComputeEstimate(null);
    setLocalMessage("Starting local Pyodide worker…");
    setLocalRunning(true);
    let requestId: string | null = null;
    try {
      const client = localClientRef.current ?? (localClientRef.current = new LocalMlWorkerClient());
      const coordinator = localCoordinatorRef.current ?? (localCoordinatorRef.current = new PyodideRunCoordinator(client));
      const modelParameters: Record<string, number> = algorithm === "mlp"
        ? { max_epochs: hyperparameters.max_epochs ?? 50, hidden_layer_sizes: hyperparameters.hidden_layer_sizes ?? 50 }
        : algorithm === "decision-tree" ? { max_depth: hyperparameters.max_depth ?? 10 }
          : ["random-forest", "adaboost", "gradient-boosting"].includes(algorithm) ? { n_estimators: hyperparameters.n_estimators ?? 50 }
            : {};
      const request: LocalTrainingPlaygroundRequest = {
        operation: "training-playground", algorithm: algorithm as LocalTrainingPlaygroundRequest["algorithm"],
        dataset_name: datasetName as LocalTrainingPlaygroundRequest["dataset_name"],
        hyperparameters: modelParameters, noise, n_samples: effectiveRows, resolution: 40,
      };
      const run = coordinator.start<LocalTrainingPlaygroundResult>(request as unknown as Record<string, unknown>, setLocalMessage, undefined, setComputeEstimate);
      requestId = run.requestId;
      localRequestRef.current = requestId;
      const output = await run.promise;
      if (localRequestRef.current !== requestId) return;
      if (!Array.isArray(output.result.frames) || output.result.frames.length < 1 || output.result.frames.length > 100
        || output.result.frames.some((frame) => !Array.isArray(frame.grid) || frame.grid.length !== output.result.resolution
          || frame.grid.some((row) => row.length !== output.result.resolution || row.some((value) => !Number.isFinite(value))))) {
        throw new Error("The local worker returned invalid training playback frames.");
      }
      setFrames(output.result.frames);
      setCurrentFrame(0);
      localResultConfigKeyRef.current = localConfigKey;
      setLocalMessage(`Computed model states on ${datasetName} · ${effectiveRows} rows${nSamples > MAX_PLAYBACK_ROWS ? ` (playback cap; workspace is set to ${nSamples} rows)` : ""} · noise ${noise} · seed ${output.provenance.seed} · Pyodide ${output.provenance.pyodide_version} · scikit-learn ${output.provenance.scikit_learn_version}. Playback uses fitted-estimator outputs at ${output.result.resolution} × ${output.result.resolution} grid resolution.`);
    } catch (cause) {
      if (!(cause instanceof DOMException && cause.name === "AbortError")) setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      if (localRequestRef.current === requestId) {
        localRequestRef.current = null;
        setLocalRunning(false);
      }
    }
  };

  const cancelLocalTraining = () => {
    if (localRequestRef.current !== null) void localCoordinatorRef.current?.cancel(localRequestRef.current);
    localRequestRef.current = null;
    setLocalRunning(false);
  };

  const togglePlay = () => {
    if (playing) {
      if (playTimerRef.current) clearInterval(playTimerRef.current);
      setPlaying(false);
    } else {
      setPlaying(true);
      playTimerRef.current = setInterval(() => {
        setCurrentFrame((prev) => {
          if (prev >= frames.length - 1) {
            if (playTimerRef.current) clearInterval(playTimerRef.current);
            setPlaying(false);
            return prev;
          }
          return prev + 1;
        });
      }, 100);
    }
  };

  useEffect(() => {
    return () => {
      if (playTimerRef.current) clearInterval(playTimerRef.current);
      if (localRequestRef.current !== null) void localCoordinatorRef.current?.cancel(localRequestRef.current);
      localClientRef.current?.dispose();
    };
  }, []);

  // Draw grid surface with axes and decision boundary.
  useEffect(() => {
    const frame = frames[currentFrame];
    if (!frame?.grid || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const grid = frame.grid;
    const rows = grid.length;
    const cols = grid[0]?.length || 0;
    if (cols === 0 || rows === 0) return;
    const W = canvas.width;
    const H = canvas.height;
    const PAD_L = 56;
    const PAD_B = 44;
    const PAD_T = 12;
    const PAD_R = 12;
    const plotW = Math.max(10, W - PAD_L - PAD_R);
    const plotH = Math.max(10, H - PAD_T - PAD_B);

    const imageData = ctx.createImageData(cols, rows);
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const val = grid[rows - 1 - y][x];
        const idx = (y * cols + x) * 4;
        if (frame.grid_kind === "predicted-class") {
          const color = CLASS_COLORS[Math.round(val) % CLASS_COLORS.length];
          imageData.data[idx] = color[0];
          imageData.data[idx + 1] = color[1];
          imageData.data[idx + 2] = color[2];
          imageData.data[idx + 3] = 210;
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
    const offscreen = document.createElement("canvas");
    offscreen.width = cols;
    offscreen.height = rows;
    offscreen.getContext("2d")!.putImageData(imageData, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(offscreen, PAD_L, PAD_T, plotW, plotH);

    ctx.save();
    ctx.beginPath();
    ctx.rect(PAD_L, PAD_T, plotW, plotH);
    ctx.clip();
    if (frame.grid_kind === "predicted-class") {
      ctx.strokeStyle = "rgba(20,20,20,0.75)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      const cw = plotW / cols;
      const ch = plotH / rows;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const yTop = PAD_T + (rows - 1 - r) * ch;
          if (c + 1 < cols && Math.round(grid[r][c]) !== Math.round(grid[r][c + 1])) {
            ctx.moveTo(PAD_L + (c + 1) * cw, yTop);
            ctx.lineTo(PAD_L + (c + 1) * cw, yTop + ch);
          }
          if (r + 1 < rows && Math.round(grid[r][c]) !== Math.round(grid[r + 1][c])) {
            ctx.moveTo(PAD_L + c * cw, yTop);
            ctx.lineTo(PAD_L + (c + 1) * cw, yTop);
          }
        }
      }
      ctx.stroke();
    } else {
      ctx.strokeStyle = "#191919";
      ctx.lineWidth = 1.8;
      traceBoundary(ctx, grid, 0.5, PAD_L, PAD_T, plotW, plotH);
    }
    ctx.restore();

    const bounds = frame.grid_bounds ?? { x_min: -1, x_max: 1, y_min: -1, y_max: 1 };
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(PAD_L, PAD_T);
    ctx.lineTo(PAD_L, PAD_T + plotH);
    ctx.lineTo(PAD_L + plotW, PAD_T + plotH);
    ctx.stroke();
    ctx.font = "10px sans-serif";
    ctx.fillStyle = "#64748b";
    for (let i = 0; i <= 4; i++) {
      const f = i / 4;
      ctx.textAlign = "center";
      ctx.fillText(formatTick(bounds.x_min + f * (bounds.x_max - bounds.x_min)), PAD_L + f * plotW, PAD_T + plotH + 16, 64);
      ctx.textAlign = "right";
      ctx.fillText(formatTick(bounds.y_min + f * (bounds.y_max - bounds.y_min)), PAD_L - 6, PAD_T + plotH - f * plotH + 3, 52);
    }
    ctx.textAlign = "center";
    ctx.fillText("Feature 1", PAD_L + plotW / 2, H - 4, plotW);
    ctx.save();
    ctx.translate(14, PAD_T + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Feature 2", 0, 0, plotH);
    ctx.restore();
  }, [frames, currentFrame]);

  // Draw loss/accuracy curve with axis titles and an epoch-accurate marker.
  useEffect(() => {
    const frame = frames[currentFrame];
    const history = frame?.loss_history || frame?.accuracy_history;
    if (!lossCanvasRef.current) return;
    const canvas = lossCanvasRef.current;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    const padL = 52;
    const padR = 16;
    const padT = 14;
    const padB = 36;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);

    ctx.fillStyle = "var(--background, #fff)";
    ctx.fillRect(0, 0, w, h);

    if (!history || history.length < 2) {
      ctx.fillStyle = "#64748b";
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No history curve in this frame.", w / 2, h / 2, plotW);
      return;
    }

    const finiteHistory = history.filter((v) => Number.isFinite(v));
    const minVal = Math.min(...finiteHistory);
    const maxVal = Math.max(...finiteHistory);
    const range = maxVal - minVal || 1;

    // Grid lines
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 0.5;
    for (let i = 0; i <= 4; i++) {
      const y = padT + (i / 4) * plotH;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
    }

    // Line (skipping non-finite samples)
    ctx.strokeStyle = "#3b82f6";
    ctx.lineWidth = 2;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < history.length; i++) {
      if (!Number.isFinite(history[i])) continue;
      const x = padL + (i / (history.length - 1)) * plotW;
      const y = padT + (1 - (history[i] - minVal) / range) * plotH;
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Current point: index by the frame's own stage counter when present.
    const stageIndex = frame.epoch
      ? frame.epoch - 1
      : frame.n_trees
        ? frame.n_trees - 1
        : currentFrame;
    const markerIndex = Math.max(0, Math.min(history.length - 1, stageIndex));
    if (Number.isFinite(history[markerIndex])) {
      const cx = padL + (markerIndex / (history.length - 1)) * plotW;
      const cy = padT + (1 - (history[markerIndex] - minVal) / range) * plotH;
      ctx.fillStyle = "#3b82f6";
      ctx.beginPath();
      ctx.arc(cx, cy, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#1e3a5f";
      ctx.font = "bold 11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(history[markerIndex].toFixed(3), cx, Math.max(12, cy - 10), 90);
    }

    // Axis labels and titles
    ctx.fillStyle = "#64748b";
    ctx.font = "10px sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(maxVal.toFixed(3), padL - 4, padT + 4);
    ctx.fillText(minVal.toFixed(3), padL - 4, padT + plotH + 4);
    ctx.textAlign = "left";
    ctx.fillText("1", padL, padT + plotH + 16);
    ctx.textAlign = "right";
    ctx.fillText(String(history.length), padL + plotW, padT + plotH + 16);
    ctx.textAlign = "center";
    ctx.fillText(frame.loss_history ? "Iteration" : "Stage", padL + plotW / 2, h - 4, plotW);
    ctx.save();
    ctx.translate(14, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(frame.loss_history ? "Loss" : "Accuracy", 0, 0, plotH);
    ctx.restore();
  }, [frames, currentFrame]);

  const frame = frames[currentFrame];
  const ineligibilityReason = playbackReason(algorithm, datasetName, nSamples);
  const localInputEligible = !ineligibilityReason
    && Number.isFinite(noise) && noise >= 0 && noise <= 5;
  const progress = frame ? (
    frame.epoch ? `${frame.epoch}/${frame.total_epochs}` :
    frame.depth ? `${frame.depth}/${frame.max_depth}` :
    frame.k ? `k=${frame.k}/${frame.max_k}` :
    frame.n_trees ? `${frame.n_trees}/${frame.total_trees}` :
    `${currentFrame + 1}/${frames.length}`
  ) : "";

  return (
    <div className="space-y-4">
      <h3 className="text-sm font-medium text-foreground">Training Playground</h3>
      <p className="text-[11px] text-muted-foreground">Frames inspect fitted model states as their iteration, tree count, depth, or neighbor count changes. Accuracy is measured on the same rows used to fit each model, so it does not estimate held-out performance. Binary surfaces show class 1 probability; multiclass surfaces show predicted class regions.</p>

      <div className="flex flex-wrap items-center gap-2">
        <button onClick={localRunning ? cancelLocalTraining : () => void startLocalTraining()} disabled={!localRunning && !localInputEligible}
          className="px-3 py-1.5 rounded-md bg-primary text-primary-foreground text-xs font-medium hover:bg-primary/90 disabled:opacity-50 transition-colors">
          {localRunning ? "Cancel local run" : "Run locally"}
        </button>
        {frames.length > 0 && (
          <>
            <button onClick={() => setCurrentFrame(0)} disabled={currentFrame === 0} aria-label="First frame" className="px-2 py-1 rounded border border-border text-xs disabled:opacity-40">⏮</button>
            <button onClick={() => setCurrentFrame(Math.max(0, currentFrame - 1))} aria-label="Previous frame" className="px-2 py-1 rounded border border-border text-xs">◀</button>
            <button onClick={togglePlay} aria-label={playing ? "Pause playback" : "Play playback"} className="px-2 py-1 rounded border border-border text-xs">{playing ? "⏸" : "▶"}</button>
            <button onClick={() => setCurrentFrame(Math.min(frames.length - 1, currentFrame + 1))} aria-label="Next frame" className="px-2 py-1 rounded border border-border text-xs">▶</button>
            <button onClick={() => setCurrentFrame(frames.length - 1)} disabled={currentFrame === frames.length - 1} aria-label="Last frame" className="px-2 py-1 rounded border border-border text-xs disabled:opacity-40">⏭</button>
            <input type="range" min={0} max={frames.length - 1} value={currentFrame}
              onChange={(e) => setCurrentFrame(Number(e.target.value))} className="flex-1" />
            <span className="text-xs font-mono text-muted-foreground">{progress}</span>
          </>
        )}
      </div>

      {(localMessage || localRunning) && <p className="text-[11px] text-muted-foreground" role="status" aria-live="polite">{localRunning ? `${localMessage} Calculation runs in a worker; computed frames appear when ready.` : localMessage}</p>}
      {computeEstimate && <ComputeEstimateNote estimate={computeEstimate} />}
      {ineligibilityReason ? (
        <p className="text-[11px] text-amber-700 dark:text-amber-400" role="status">{ineligibilityReason}</p>
      ) : !localInputEligible ? (
        <p className="text-[11px] text-amber-700 dark:text-amber-400" role="status">Live training needs noise between 0 and 5; the workspace noise is {noise}. Adjust Noise in the sidebar, then run again.</p>
      ) : nSamples > MAX_PLAYBACK_ROWS ? (
        <p className="text-[11px] text-muted-foreground" role="status">Playback runs on a seeded {MAX_PLAYBACK_ROWS}-row dataset (workspace is set to {nSamples} rows, capped for frame generation).</p>
      ) : (
        <p className="text-[11px] text-muted-foreground" role="status">Live training fits the selected algorithm on a seeded synthetic dataset in this browser and records its model states as playback frames.</p>
      )}

      {error && <div className="text-xs text-red-500">{error}</div>}

      {frame && (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div className="border border-border rounded-lg p-2">
            <div className="text-[10px] text-muted-foreground mb-1">{frame.grid_kind === "predicted-class" ? "Predicted class regions" : "Class 1 probability surface (0.5 is the decision boundary)"}</div>
            <canvas ref={canvasRef} width={480} height={480} role="img" aria-label="Training decision surface for the current playback frame; dark line or edges mark the decision boundary" className="w-full h-auto rounded border border-border" />
            <p className="mt-1 text-[10px] text-muted-foreground">{frame.grid_kind === "predicted-class" ? "Dark edges mark class boundaries. Feature axes show the fitted grid range." : "Dark line: 0.5 probability decision boundary · shaded area: class-1 probability."}</p>
            {frame.grid_kind === "predicted-class" && frame.class_count && <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[10px] text-muted-foreground" aria-label="Predicted class legend">
              {Array.from({ length: frame.class_count }, (_, classIndex) => <span key={classIndex} className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-sm" style={{ backgroundColor: `rgb(${CLASS_COLORS[classIndex % CLASS_COLORS.length].join(",")})` }} />Class {classIndex}</span>)}
            </div>}
          </div>
          <div className="border border-border rounded-lg p-2">
            <div className="text-[10px] text-muted-foreground mb-1">{frame.loss_history ? "Loss Curve" : "Accuracy History"}</div>
            <canvas ref={lossCanvasRef} width={500} height={300} role="img" aria-label={frame.loss_history ? "Loss curve across iterations; dot marks the current frame" : "Accuracy history across stages; dot marks the current frame"} className="w-full h-auto" />
          </div>
        </div>
      )}

      {frame && (
        <div className="flex flex-wrap gap-3 text-xs">
          {frame.train_accuracy !== undefined && (
            <div className="px-2 py-1 rounded bg-muted">
              <span className="text-muted-foreground">Accuracy: </span>
              <span className="font-mono font-semibold">{(frame.train_accuracy * 100).toFixed(1)}%</span>
            </div>
          )}
          {frame.loss !== undefined && (
            <div className="px-2 py-1 rounded bg-muted">
              <span className="text-muted-foreground">Loss: </span>
              <span className="font-mono font-semibold">{frame.loss.toFixed(4)}</span>
            </div>
          )}
          {frame.n_leaves !== undefined && (
            <div className="px-2 py-1 rounded bg-muted">
              <span className="text-muted-foreground">Leaves: </span>
              <span className="font-mono font-semibold">{frame.n_leaves}</span>
            </div>
          )}
          {(() => {
            const coef = frame.weights?.coef;
            return Array.isArray(coef) ? (
              <div className="px-2 py-1 rounded bg-muted">
                <span className="text-muted-foreground">Weights: </span>
                <span className="font-mono">[{(coef as number[]).map((w: number) => w.toFixed(2)).join(", ")}]</span>
              </div>
            ) : null;
          })()}
        </div>
      )}
    </div>
  );
}
