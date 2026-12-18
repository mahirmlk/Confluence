"use client";

import React, { useRef, useEffect, useCallback, useState } from "react";
import { WS_URL } from "@confluence/app-core/config";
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
}

export function StreamingViz({
  algorithm,
  datasetName,
  hyperparameters,
  resolution,
  noise = 0.5,
  nSamples = 300,
  localFirstMode = false,
  width = 600,
  height = 600,
}: StreamingVizProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const framesRef = useRef<StreamFrame[]>([]);
  const [currentStep, setCurrentStep] = useState(0);
  const [totalSteps, setTotalSteps] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [connected, setConnected] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [localMessage, setLocalMessage] = useState("");
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [localRunning, setLocalRunning] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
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

  const drawGrid = useCallback((grid: number[][], gridKind: StreamFrame["grid_kind"] = "probability", classCount = 2) => {
    const canvas = canvasRef.current;
    if (!canvas || !grid.length) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const rows = grid.length;
    const cols = grid[0].length;
    const imageData = ctx.createImageData(cols, rows);
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const raw = grid[rows - 1 - y][x];
        const idx = (y * cols + x) * 4;
        if (gridKind === "predicted-class" && Number.isInteger(raw) && raw >= 0 && raw < classCount) {
          const palette = [[59, 130, 246], [239, 68, 68], [34, 197, 94], [168, 85, 247], [245, 158, 11], [20, 184, 166], [236, 72, 153], [100, 116, 139]];
          const color = palette[raw % palette.length];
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
    ctx.drawImage(offscreen, 0, 0, width, height);
  }, [width, height]);

  const startStream = useCallback(() => {
    if (localRequestRef.current !== null) void localCoordinatorRef.current?.cancel(localRequestRef.current);
    localRequestRef.current = null;
    localResultConfigKeyRef.current = null;
    setLocalRunning(false);
    setComputeEstimate(null);
    if (wsRef.current) wsRef.current.close();
    setStreamError(null);

    const wsUrl = `${WS_URL}/ws/stream`;
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => {
      setConnected(true);
      framesRef.current = [];
      setCurrentStep(0);
      ws.send(JSON.stringify({
        algorithm,
        hyperparameters,
        dataset_name: datasetName,
        resolution,
        noise,
        n_samples: nSamples,
      }));
    };

    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.type === "frame") {
        const frame: StreamFrame = { grid: msg.grid, grid_kind: msg.grid_kind, class_count: msg.class_count };
        framesRef.current.push(frame);
        setTotalSteps(msg.total_steps);
        setCurrentStep(msg.step);
        // A reduced-motion user can inspect frames after the stream completes
        // and step through them manually without a rapidly changing canvas.
        if (!reducedMotionRef.current) drawGrid(frame.grid, frame.grid_kind, frame.class_count);
      } else if (msg.type === "done") {
        if (reducedMotionRef.current && framesRef.current.length > 0) {
          const frame = framesRef.current[framesRef.current.length - 1];
          drawGrid(frame.grid, frame.grid_kind, frame.class_count);
        }
        setConnected(false);
        setIsPlaying(false);
      } else if (msg.type === "error") {
        setStreamError(msg.message);
        setConnected(false);
      }
    };

    ws.onclose = () => setConnected(false);
  }, [algorithm, hyperparameters, datasetName, resolution, noise, nSamples, drawGrid]);

  const startLocalStream = useCallback(async () => {
    const datasets = new Set(["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"]);
    const algorithms = new Set(["sgd", "mlp", "decision-tree", "knn", "adaboost", "gradient-boosting", "random-forest"]);
    if (!algorithms.has(algorithm) || !datasets.has(datasetName) || nSamples < 20 || nSamples > 250) {
      setStreamError("Local playback supports the seven listed algorithms on nine seeded datasets, with 20–250 rows. Choose the explicit server fallback for this configuration.");
      return;
    }
    if (localRequestRef.current !== null) void localCoordinatorRef.current?.cancel(localRequestRef.current);
    wsRef.current?.close();
    setConnected(false);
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
        ? Math.max(1, Math.min(Math.trunc(requestedK), 30, nSamples))
        : Math.min(15, nSamples);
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
        hyperparameters: modelParameters, noise, n_samples: nSamples, resolution: 40,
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
      drawGrid(frames[0].grid, frames[0].grid_kind, frames[0].class_count);
      setLocalMessage(`Computed fitted-estimator frames locally · ${datasetName} · ${nSamples} rows · seed ${output.provenance.seed} · Pyodide ${output.provenance.pyodide_version} · scikit-learn ${output.provenance.scikit_learn_version}.`);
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
          drawGrid(frame.grid, frame.grid_kind, frame.class_count);
          setCurrentStep(frameIdx + 1);
          frameIdx++;
          animFrameRef.current = requestAnimationFrame(() => {
            playbackTimerRef.current = setTimeout(play, 80);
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
      wsRef.current?.close();
      if (localRequestRef.current !== null) void localCoordinatorRef.current?.cancel(localRequestRef.current);
      localClientRef.current?.dispose();
    };
  }, []);

  const handleStepChange = (step: number) => {
    setCurrentStep(step);
    if (framesRef.current[step - 1]) {
      const frame = framesRef.current[step - 1];
      drawGrid(frame.grid, frame.grid_kind, frame.class_count);
    }
  };

  return (
    <div className="space-y-3 max-md:space-y-4">
      <div className="flex items-center gap-2 flex-wrap">
        <button
          onClick={() => localFirstMode ? void startLocalStream() : startStream()}
          disabled={connected || localRunning}
          className="px-3 py-1.5 max-md:px-4 max-md:py-2.5 max-md:min-h-[44px] rounded-md text-xs font-medium bg-primary text-primary-foreground hover:bg-primary/90 disabled:opacity-50 transition-colors"
        >
          {connected || localRunning ? localFirstMode ? "Computing locally…" : "Streaming..." : "Start Training Animation"}
        </button>
        {localFirstMode && <button onClick={startStream} disabled={connected || localRunning} className="px-3 py-1.5 max-md:px-4 max-md:py-2.5 max-md:min-h-[44px] rounded-md text-xs font-medium border border-border hover:bg-secondary">Use server fallback</button>}
        {localRunning && <button onClick={cancelLocalStream} className="px-3 py-1.5 max-md:px-4 max-md:py-2.5 max-md:min-h-[44px] rounded-md text-xs font-medium border border-border hover:bg-secondary">Cancel local run</button>}
        <span className="text-xs text-muted-foreground">
          {connected ? reducedMotion ? "Training; final frame appears when complete" : `Frame ${currentStep}/${totalSteps}` : localRunning ? localMessage || "Computing in browser" : "Ready"}
        </span>
      </div>
      {computeEstimate && <ComputeEstimateNote estimate={computeEstimate} />}
      {streamError && (
        <div className="text-xs text-red-500 bg-red-500/10 border border-red-500/20 rounded-md px-3 py-2">
          {streamError}
        </div>
      )}
      <div className="text-[10px] text-muted-foreground">
        Supported: AdaBoost, Gradient Boosting, Random Forest, SGD, Decision Tree, KNN, MLP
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
