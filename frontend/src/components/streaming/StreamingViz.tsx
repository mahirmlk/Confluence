"use client";

import React, { useRef, useEffect, useCallback, useState } from "react";
import { LocalMlWorkerClient, type LocalTrainingPlaygroundRequest, type LocalTrainingPlaygroundResult } from "@confluence/compute-core/local-ml";
import { PyodideRunCoordinator } from "@confluence/compute-core/pyodide-run-coordinator";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";

interface ScrubberTimelineProps {
  currentStep: number;
  totalSteps: number;
  isPlaying: boolean;
  reducedMotion: boolean;
  onStepChange: (step: number) => void;
  onPlayPause: () => void;
}

export function ScrubberTimeline({
  currentStep,
  totalSteps,
  isPlaying,
  reducedMotion,
  onStepChange,
  onPlayPause,
}: ScrubberTimelineProps) {
  return (
    <div className="flex items-center gap-3 w-full">
      <button
        onClick={onPlayPause}
        disabled={reducedMotion && currentStep >= totalSteps}
        aria-label={reducedMotion ? "Advance one training frame" : isPlaying ? "Pause training playback" : "Play training playback"}
        title={reducedMotion ? "Advance one frame at a time because reduced motion is enabled" : undefined}
        className="w-8 h-8 max-md:w-11 max-md:h-11 max-md:min-w-[44px] max-md:min-h-[44px] rounded-full bg-primary text-primary-foreground flex items-center justify-center text-xs hover:bg-primary/90 transition-colors"
      >
        {!reducedMotion && isPlaying ? "||" : ">"}
      </button>
      <div className="flex-1 flex items-center">
        <input
          type="range"
          min={1}
          max={totalSteps}
          value={currentStep}
          aria-label="Training frame"
          aria-valuetext={`Frame ${currentStep} of ${totalSteps}`}
          onChange={(e) => onStepChange(parseInt(e.target.value))}
          className="w-full h-1.5 max-md:h-10 bg-secondary rounded-full appearance-none cursor-pointer accent-primary"
        />
      </div>
      <output className="text-xs font-mono text-muted-foreground w-16 text-right" aria-label="Current training frame">
        {currentStep}/{totalSteps}
      </output>
    </div>
  );
}

interface StreamingVizProps {
  algorithm: string;
  datasetName: string;
  hyperparameters: Record<string, number>;
  resolution: number;
  noise?: number;
  nSamples?: number;
  localFirstMode?: boolean;
  width?: number;
  height?: number;
}

interface StreamFrame {
  grid: number[][];
  grid_kind?: "probability" | "predicted-class";
  class_count?: number;
  grid_bounds?: { x_min: number; x_max: number; y_min: number; y_max: number };
  epoch?: number;
  total_epochs?: number;
  depth?: number;
  max_depth?: number;
  k?: number;
  max_k?: number;
  n_trees?: number;
  total_trees?: number;
}

export const PLAYBACK_DATASETS = new Set(["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"]);
export const PLAYBACK_ALGORITHMS = new Set(["sgd", "mlp", "decision-tree", "knn", "adaboost", "gradient-boosting", "random-forest"]);
export const MIN_PLAYBACK_ROWS = 20;
export const MAX_PLAYBACK_ROWS = 500;
export const PLAYBACK_CLASS_PALETTE = [[59, 130, 246], [239, 68, 68], [34, 197, 94], [168, 85, 247], [245, 158, 11], [20, 184, 166], [236, 72, 153], [100, 116, 139]] as const;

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
  // Edge crossing points per cell: 0=top 1=right 2=bottom 3=left.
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

export function StreamingViz({
  algorithm,
  datasetName,
  hyperparameters,
  resolution,
  noise = 0.5,
  nSamples = 300,
  width = 600,
  height = 600,
}: StreamingVizProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const framesRef = useRef<StreamFrame[]>([]);
  const [currentStep, setCurrentStep] = useState(0);
  const [totalSteps, setTotalSteps] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [localMessage, setLocalMessage] = useState("");
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [localRunning, setLocalRunning] = useState(false);
  const [speed, setSpeed] = useState(1);
  const speedRef = useRef(1);
  const changeSpeed = (value: number) => {
    setSpeed(value);
    speedRef.current = value;
  };
  const localClientRef = useRef<LocalMlWorkerClient | null>(null);
  const localCoordinatorRef = useRef<PyodideRunCoordinator | null>(null);
  const localRequestRef = useRef<string | null>(null);
  const localConfigKey = JSON.stringify([algorithm, hyperparameters, datasetName, resolution, noise, nSamples]);
  const localConfigKeyRef = useRef(localConfigKey);
  const localResultConfigKeyRef = useRef<string | null>(null);
  const animFrameRef = useRef<number | null>(null);
  const playbackTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const reducedMotionRef = useRef(false);

  useEffect(() => {
    if (localConfigKeyRef.current === localConfigKey) return;
    localConfigKeyRef.current = localConfigKey;
    const staleRequest = localRequestRef.current;
    if (staleRequest !== null) void localCoordinatorRef.current?.cancel(staleRequest);
    localRequestRef.current = null;
    setLocalRunning(false);
    setComputeEstimate(null);
    if (staleRequest !== null || localResultConfigKeyRef.current !== null) {
      framesRef.current = [];
      setCurrentStep(0);
      setTotalSteps(0);
      setLocalMessage("Configuration changed. Run the experiment again to inspect its current fitted-estimator frames.");
    }
    localResultConfigKeyRef.current = null;
  }, [localConfigKey]);

  useEffect(() => {
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    const updatePreference = () => {
      reducedMotionRef.current = query.matches;
      setReducedMotion(query.matches);
    };
    updatePreference();
    query.addEventListener("change", updatePreference);
    return () => query.removeEventListener("change", updatePreference);
  }, []);

  const drawGrid = useCallback((frame: StreamFrame) => {
    const canvas = canvasRef.current;
    const grid = frame?.grid;
    if (!canvas || !grid?.length) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const gridKind = frame.grid_kind ?? "probability";
    const classCount = frame.class_count ?? 2;
    const rows = grid.length;
    const cols = grid[0]?.length ?? 0;
    if (cols === 0) return;
    const PAD_L = 56;
    const PAD_B = 44;
    const PAD_T = 12;
    const PAD_R = 12;
    const plotW = Math.max(10, width - PAD_L - PAD_R);
    const plotH = Math.max(10, height - PAD_T - PAD_B);

    const imageData = ctx.createImageData(cols, rows);
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const raw = grid[rows - 1 - y][x];
        const idx = (y * cols + x) * 4;
        if (gridKind === "predicted-class" && Number.isInteger(raw) && raw >= 0 && raw < classCount) {
          const color = PLAYBACK_CLASS_PALETTE[raw % PLAYBACK_CLASS_PALETTE.length];
          imageData.data[idx] = color[0];
          imageData.data[idx + 1] = color[1];
          imageData.data[idx + 2] = color[2];
        } else {
          const v = Math.max(0, Math.min(1, raw));
          imageData.data[idx] = Math.round(59 + 196 * (1 - v));
          imageData.data[idx + 1] = Math.round(130 + 125 * (1 - v));
          imageData.data[idx + 2] = Math.round(246 - 100 * (1 - v));
        }
        imageData.data[idx + 3] = 220;
      }
    }

    const offscreen = document.createElement("canvas");
    offscreen.width = cols;
    offscreen.height = rows;
    const offCtx = offscreen.getContext("2d")!;
    offCtx.putImageData(imageData, 0, 0);

    ctx.clearRect(0, 0, width, height);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(offscreen, PAD_L, PAD_T, plotW, plotH);

    // Decision boundary: contour at p=0.5, or class-change edges.
    ctx.save();
    ctx.beginPath();
    ctx.rect(PAD_L, PAD_T, plotW, plotH);
    ctx.clip();
    if (gridKind === "predicted-class") {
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

    // Axes, ticks, and labels in data units.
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
    ctx.fillText("Feature 1", PAD_L + plotW / 2, height - 4, plotW);
    ctx.save();
    ctx.translate(14, PAD_T + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Feature 2", 0, 0, plotH);
    ctx.restore();
  }, [width, height]);

  const startLocalStream = useCallback(async () => {
    if (!PLAYBACK_ALGORITHMS.has(algorithm)) {
      setStreamError(`Live training playback does not support “${algorithm}”. Supported algorithms: SGD, MLP, decision tree, KNN, AdaBoost, gradient boosting, random forest. Choose one in the sidebar, then start again.`);
      return;
    }
    if (!PLAYBACK_DATASETS.has(datasetName)) {
      setStreamError(`Live training playback needs a seeded synthetic dataset; “${datasetName}” is not one of the nine supported (blobs, blobs-3class, blobs-4class, moons, circles, spirals, xor, linearly-separable, checkerboard). Choose one in the sidebar.`);
      return;
    }
    if (!Number.isInteger(nSamples) || nSamples < MIN_PLAYBACK_ROWS) {
      setStreamError(`Live training needs at least ${MIN_PLAYBACK_ROWS} rows; the workspace is set to ${nSamples}. Raise Samples in the sidebar, then start again.`);
      return;
    }
    const effectiveRows = Math.min(MAX_PLAYBACK_ROWS, nSamples);
    if (localRequestRef.current !== null) void localCoordinatorRef.current?.cancel(localRequestRef.current);
    setIsPlaying(false);
    setStreamError(null);
    framesRef.current = [];
    setCurrentStep(0);
    setTotalSteps(0);
    setLocalMessage("Starting local Pyodide worker…");
    setLocalRunning(true);
    let requestId: number | string | null = null;
    try {
      const client = localClientRef.current ?? (localClientRef.current = new LocalMlWorkerClient());
      const coordinator = localCoordinatorRef.current ?? (localCoordinatorRef.current = new PyodideRunCoordinator(client));
      const localAlgorithm = algorithm === "sgd" ? "logistic-regression" : algorithm;
      const requestedK = hyperparameters.n_neighbors ?? 15;
      const boundedMaxK = Number.isFinite(requestedK)
        ? Math.max(1, Math.min(Math.trunc(requestedK), 30, effectiveRows))
        : Math.min(15, effectiveRows);
      const modelParameters: Record<string, number> = algorithm === "sgd"
        ? { n_epochs: Math.min(hyperparameters.n_epochs ?? 20, 100) }
        : localAlgorithm === "mlp"
        ? { max_epochs: Math.min(hyperparameters.max_epochs ?? 50, 100), hidden_layer_sizes: Math.min(hyperparameters.hidden_layer_sizes ?? 100, 100) }
        : localAlgorithm === "decision-tree" ? { max_depth: Math.min(hyperparameters.max_depth ?? 10, 20) }
          : localAlgorithm === "knn" ? { max_k: boundedMaxK }
          : { n_estimators: Math.min(hyperparameters.n_estimators ?? 50, 100) };
      const request: LocalTrainingPlaygroundRequest = {
        operation: "training-playground", algorithm: localAlgorithm as LocalTrainingPlaygroundRequest["algorithm"],
        dataset_name: datasetName as LocalTrainingPlaygroundRequest["dataset_name"],
        hyperparameters: modelParameters, noise, n_samples: effectiveRows, resolution: 40,
      };
      const run = coordinator.start<LocalTrainingPlaygroundResult>(request as unknown as Record<string, unknown>, setLocalMessage, undefined, setComputeEstimate);
      requestId = run.requestId;
      localRequestRef.current = requestId;
      const output = await run.promise;
      if (localRequestRef.current !== requestId) return;
      const frames = output.result.frames;
      if (!Array.isArray(frames) || frames.length < 1 || frames.length > 100
        || frames.some((frame) => !Array.isArray(frame.grid) || frame.grid.length !== output.result.resolution
          || frame.grid.some((row) => row.length !== output.result.resolution || row.some((value) => !Number.isFinite(value))))) {
        throw new Error("The local worker returned invalid streaming frames.");
      }
      framesRef.current = frames;
      localResultConfigKeyRef.current = JSON.stringify([algorithm, hyperparameters, datasetName, resolution, noise, nSamples]);
      setTotalSteps(frames.length);
      setCurrentStep(1);
      drawGrid(frames[0]);
      setLocalMessage(`Computed fitted-estimator frames locally · ${datasetName} · ${effectiveRows} rows${nSamples > MAX_PLAYBACK_ROWS ? ` (playback cap; workspace is set to ${nSamples} rows)` : ""} · seed ${output.provenance.seed} · Pyodide ${output.provenance.pyodide_version} · scikit-learn ${output.provenance.scikit_learn_version}.`);
    } catch (cause) {
      if (!(cause instanceof DOMException && cause.name === "AbortError")) setStreamError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      if (localRequestRef.current === requestId) {
        localRequestRef.current = null;
        setLocalRunning(false);
      }
    }
  }, [algorithm, datasetName, hyperparameters, nSamples, resolution, noise, drawGrid]);

  const cancelLocalStream = () => {
    if (localRequestRef.current !== null) void localCoordinatorRef.current?.cancel(localRequestRef.current);
    localRequestRef.current = null;
    setLocalRunning(false);
    setLocalMessage("Local computation canceled.");
  };

  useEffect(() => {
    if (reducedMotion && isPlaying) {
      // If the OS preference changes during playback, stop the timed sequence.
      setIsPlaying(false);
      return;
    }
    if (isPlaying && framesRef.current.length > 0) {
      let frameIdx = 0;
      const play = () => {
        if (frameIdx < framesRef.current.length) {
          const frame = framesRef.current[frameIdx];
          drawGrid(frame);
          setCurrentStep(frameIdx + 1);
          frameIdx++;
          animFrameRef.current = requestAnimationFrame(() => {
            playbackTimerRef.current = setTimeout(play, 80 / speedRef.current);
          });
        } else {
          setIsPlaying(false);
        }
      };
      play();
    }
    return () => {
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
      if (playbackTimerRef.current) clearTimeout(playbackTimerRef.current);
    };
  }, [isPlaying, reducedMotion, drawGrid]);

  useEffect(() => {
    return () => {
      if (localRequestRef.current !== null) void localCoordinatorRef.current?.cancel(localRequestRef.current);
      localClientRef.current?.dispose();
    };
  }, []);

  const handleStepChange = (step: number) => {
    setCurrentStep(step);
    if (framesRef.current[step - 1]) {
      drawGrid(framesRef.current[step - 1]);
    }
  };

  const currentFrame = framesRef.current[currentStep - 1];
  const frameMeta = currentFrame
    ? currentFrame.epoch
      ? `epoch ${currentFrame.epoch}/${currentFrame.total_epochs}`
      : currentFrame.depth
        ? `depth ${currentFrame.depth}/${currentFrame.max_depth}`
        : currentFrame.k
          ? `k=${currentFrame.k}/${currentFrame.max_k}`
          : currentFrame.n_trees
            ? `${currentFrame.n_trees}/${currentFrame.total_trees} trees`
            : ""
    : "";

  return (
    <div className="space-y-3 max-md:space-y-4">
      <div className="flex items-center gap-2 flex-wrap">
        <button
          onClick={() => void startLocalStream()}
          disabled={localRunning}
          className="px-3 py-1.5 max-md:px-4 max-md:py-2.5 max-md:min-h-[44px] rounded-md text-xs font-medium bg-primary text-primary-foreground hover:bg-primary/90 disabled:opacity-50 transition-colors"
        >
          {localRunning ? "Computing locally…" : "Start Training Animation"}
        </button>
        {localRunning && <button onClick={cancelLocalStream} className="px-3 py-1.5 max-md:px-4 max-md:py-2.5 max-md:min-h-[44px] rounded-md text-xs font-medium border border-border hover:bg-secondary">Cancel local run</button>}
        <span className="text-xs text-muted-foreground">
          {localRunning ? localMessage || "Computing in browser" : totalSteps > 0 ? `Frame ${currentStep}/${totalSteps}${frameMeta ? ` · ${frameMeta}` : ""}` : "Ready"}
        </span>
        <label className="text-xs text-muted-foreground inline-flex items-center gap-1">
          Speed
          <select
            aria-label="Playback speed"
            value={speed}
            onChange={(e) => changeSpeed(Number(e.target.value))}
            className="rounded border border-border bg-background px-1 py-1 text-xs text-foreground"
          >
            <option value={0.5}>0.5×</option>
            <option value={1}>1×</option>
            <option value={2}>2×</option>
            <option value={4}>4×</option>
          </select>
        </label>
      </div>
      {computeEstimate && <ComputeEstimateNote estimate={computeEstimate} />}
      {streamError && (
        <div className="text-xs text-red-500 bg-red-500/10 border border-red-500/20 rounded-md px-3 py-2">
          {streamError}
        </div>
      )}
      <div className="text-[10px] text-muted-foreground">
        Supported: AdaBoost, Gradient Boosting, Random Forest, SGD, Decision Tree, KNN, MLP · 20–500 rows (larger workspace row counts are capped for playback and noted in the status line)
      </div>
      <canvas
        ref={canvasRef}
        width={width}
        height={height}
        role="img"
        aria-label={`Training decision surface, frame ${currentStep} of ${totalSteps || "not yet available"}`}
        className="rounded-lg border border-border max-w-full h-auto"
      >
        Training decision surface. Use the frame slider or playback control to inspect recorded frames.
      </canvas>
      {currentFrame?.grid_kind === "predicted-class" && (
        <div className="flex flex-wrap gap-x-3 gap-y-1 text-[10px] text-muted-foreground" aria-label="Predicted class legend">
          {Array.from({ length: currentFrame.class_count ?? 2 }, (_, classIndex) => (
            <span key={classIndex} className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-sm" style={{ backgroundColor: `rgb(${PLAYBACK_CLASS_PALETTE[classIndex % PLAYBACK_CLASS_PALETTE.length].join(",")})` }} />
              Class {classIndex}
            </span>
          ))}
          <span>Dark edges mark class boundaries</span>
        </div>
      )}
      {currentFrame?.grid_kind !== "predicted-class" && totalSteps > 0 && (
        <p className="text-[10px] text-muted-foreground">Dark line: 0.5 probability decision boundary · shaded area: class-1 probability</p>
      )}
      {totalSteps > 0 && (
        <ScrubberTimeline
          currentStep={currentStep}
          totalSteps={totalSteps}
          isPlaying={isPlaying}
          reducedMotion={reducedMotion}
          onStepChange={handleStepChange}
          onPlayPause={() => {
            if (reducedMotion) {
              handleStepChange(Math.min(currentStep + 1, totalSteps));
              return;
            }
            setIsPlaying(!isPlaying);
          }}
        />
      )}
    </div>
  );
}
