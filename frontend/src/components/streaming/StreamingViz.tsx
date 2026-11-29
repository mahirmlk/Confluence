"use client";

import React, { useRef, useEffect, useCallback, useState } from "react";
import { WS_URL } from "@/lib/config";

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
  width?: number;
  height?: number;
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
  const framesRef = useRef<number[][][]>([]);
  const [currentStep, setCurrentStep] = useState(0);
  const [totalSteps, setTotalSteps] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [connected, setConnected] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [streamError, setStreamError] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const animFrameRef = useRef<number | null>(null);
  const playbackTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const reducedMotionRef = useRef(false);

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

  const drawGrid = useCallback((grid: number[][]) => {
    const canvas = canvasRef.current;
    if (!canvas || !grid.length) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const rows = grid.length;
    const cols = grid[0].length;
    const imageData = ctx.createImageData(cols, rows);
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const v = Math.max(0, Math.min(1, grid[rows - 1 - y][x]));
        const idx = (y * cols + x) * 4;
        imageData.data[idx] = Math.round(59 + 196 * (1 - v));
        imageData.data[idx + 1] = Math.round(130 + 125 * (1 - v));
        imageData.data[idx + 2] = Math.round(246 - 100 * (1 - v));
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
        framesRef.current.push(msg.grid);
        setTotalSteps(msg.total_steps);
        setCurrentStep(msg.step);
        // A reduced-motion user can inspect frames after the stream completes
        // and step through them manually without a rapidly changing canvas.
        if (!reducedMotionRef.current) drawGrid(msg.grid);
      } else if (msg.type === "done") {
        if (reducedMotionRef.current && framesRef.current.length > 0) {
          drawGrid(framesRef.current[framesRef.current.length - 1]);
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
          drawGrid(framesRef.current[frameIdx]);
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
    return () => { wsRef.current?.close(); };
  }, []);

  const handleStepChange = (step: number) => {
    setCurrentStep(step);
    if (framesRef.current[step - 1]) {
      drawGrid(framesRef.current[step - 1]);
    }
  };

  return (
    <div className="space-y-3 max-md:space-y-4">
      <div className="flex items-center gap-2 flex-wrap">
        <button
          onClick={startStream}
          disabled={connected}
          className="px-3 py-1.5 max-md:px-4 max-md:py-2.5 max-md:min-h-[44px] rounded-md text-xs font-medium bg-primary text-primary-foreground hover:bg-primary/90 disabled:opacity-50 transition-colors"
        >
          {connected ? "Streaming..." : "Start Training Animation"}
        </button>
        <span className="text-xs text-muted-foreground">
          {connected ? reducedMotion ? "Training; final frame appears when complete" : `Frame ${currentStep}/${totalSteps}` : "Ready"}
        </span>
      </div>
      {streamError && (
        <div className="text-xs text-red-500 bg-red-500/10 border border-red-500/20 rounded-md px-3 py-2">
          {streamError}
        </div>
      )}
      <div className="text-[10px] text-muted-foreground">
        Supported: AdaBoost, Gradient Boosting, Random Forest, SGD, Decision Tree, MLP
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
