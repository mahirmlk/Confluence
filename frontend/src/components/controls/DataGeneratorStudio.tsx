"use client";

import React, { useState, useCallback, useRef, useEffect } from "react";
import type { LocalDatasetGeneratorRequest, LocalDatasetGeneratorResult } from "@confluence/compute-core/local-ml";
import type { CoordinatedLocalRun } from "@confluence/compute-core/pyodide-run-coordinator";
import { boundsFromPoints } from "@/components/canvas/plot-model";

interface DataGeneratorStudioProps {
  onDatasetReady: (X: number[][], y: number[], name: string) => void;
  runLocalExperiment: <T>(request: Record<string, unknown>, onProgress: (message: string) => void) => CoordinatedLocalRun<T>;
  cancelLocalExperiment: (runHandle: number | string | null) => void;
}

const GENERATORS: Array<{ name: LocalDatasetGeneratorRequest["generator"]; label: string; description: string }> = [
  { name: "spiral", label: "Spiral", description: "Interleaving spiral arms" },
  { name: "xor", label: "XOR", description: "XOR pattern distribution" },
  { name: "gaussian", label: "Gaussian", description: "Gaussian blob clusters" },
  { name: "moons", label: "Moons", description: "Interleaving half circles" },
  { name: "circles", label: "Circles", description: "Concentric circles" },
  { name: "linearly-separable", label: "Linear", description: "Linearly separable" },
  { name: "swiss-roll", label: "Swiss Roll", description: "Rolled manifold" },
];

// These generators always emit two classes; the class count is ignored
// server-side, so the studio pins it to 2 instead of promising 3 or 4.
const BINARY_GENERATORS = new Set<LocalDatasetGeneratorRequest["generator"]>([
  "xor",
  "moons",
  "circles",
  "linearly-separable",
  "swiss-roll",
]);

export function DataGeneratorStudio({ onDatasetReady, runLocalExperiment, cancelLocalExperiment }: DataGeneratorStudioProps) {
  const [generator, setGenerator] = useState<LocalDatasetGeneratorRequest["generator"]>("spiral");
  const [nSamples, setNSamples] = useState(200);
  const [noise, setNoise] = useState(0.5);
  const [nClasses, setNClasses] = useState(2);
  const [preview, setPreview] = useState<{ X: number[][]; y: number[] } | null>(null);
  const [previewConfigKey, setPreviewConfigKey] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState("");
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const runHandleRef = useRef<number | string | null>(null);
  const binaryOnly = BINARY_GENERATORS.has(generator);
  const effectiveClasses = binaryOnly ? 2 : nClasses;
  const configKey = JSON.stringify({ generator, nSamples, noise, nClasses: effectiveClasses });
  const previewIsCurrent = preview !== null && previewConfigKey === configKey;

  const fetchPreview = useCallback(async () => {
    setLoading(true);
    setError(null);
    setStatus("Starting the local Pyodide worker…");
    let activeId: number | string | null = null;
    try {
      const request: LocalDatasetGeneratorRequest = {
        operation: "dataset-generator-preview",
        generator,
        n_samples: nSamples,
        noise,
        n_classes: effectiveClasses,
      };
      const run = runLocalExperiment<LocalDatasetGeneratorResult>(request as unknown as Record<string, unknown>, setStatus);
      activeId = run.requestId;
      runHandleRef.current = activeId;
      const output = await run.promise;
      if (runHandleRef.current !== activeId) return;
      if (output.result.X.length !== nSamples || output.result.y.length !== nSamples
        || output.result.X.some((row) => row.length !== 2 || row.some((value) => !Number.isFinite(value)))
        || output.result.y.some((value) => !Number.isInteger(value) || value < 0 || value >= output.result.n_classes)) {
        throw new Error("The local generator returned malformed samples or labels.");
      }
      setPreview({ X: output.result.X, y: output.result.y });
      setPreviewConfigKey(configKey);
      setStatus(`Seeded ${generator} data · seed ${output.provenance.seed} · ${output.result.n_samples} samples · computed locally.`);
    } catch (cause) {
      if (!(cause instanceof DOMException && cause.name === "AbortError")) setError(cause instanceof Error ? cause.message : "Local generation failed.");
    } finally {
      if (runHandleRef.current === activeId) {
        runHandleRef.current = null;
        setLoading(false);
      }
    }
  }, [generator, nSamples, noise, effectiveClasses, runLocalExperiment, configKey]);

  useEffect(() => () => {
    if (runHandleRef.current !== null) cancelLocalExperiment(runHandleRef.current);
  }, [cancelLocalExperiment]);

  useEffect(() => {
    if (!preview || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "var(--background)";
    ctx.fillRect(0, 0, w, h);

    const { X, y } = preview;
    if (X.length === 0) return;

    const bounds = boundsFromPoints(X);
    if (!bounds) return;

    const pad = 20;
    const scaleX = (w - pad * 2) / (bounds.x_max - bounds.x_min);
    const scaleY = (h - pad * 2) / (bounds.y_max - bounds.y_min);

    const colors = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6"];

    for (let i = 0; i < X.length; i++) {
      if (!Number.isFinite(X[i][0]) || !Number.isFinite(X[i][1])) continue;
      const px = pad + (X[i][0] - bounds.x_min) * scaleX;
      const py = h - pad - (X[i][1] - bounds.y_min) * scaleY;
      ctx.fillStyle = colors[y[i] % colors.length];
      ctx.beginPath();
      ctx.arc(px, py, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }, [preview]);

  return (
    <div className="space-y-4">
      <h3 className="text-sm font-medium text-foreground">Data Generator Studio</h3>

      {/* Generator Selection */}
      <div className="space-y-1">
        <label className="text-xs text-muted-foreground">Generator Type</label>
        <div className="grid grid-cols-2 gap-1">
          {GENERATORS.map((g) => (
            <button
              key={g.name}
              onClick={() => setGenerator(g.name)}
              className={`px-2 py-1.5 rounded text-[10px] font-medium transition-colors text-left ${
                generator === g.name
                  ? "bg-primary text-primary-foreground"
                  : "bg-muted text-muted-foreground hover:bg-accent"
              }`}
            >
              {g.label}
            </button>
          ))}
        </div>
      </div>

      {/* Parameters */}
      <div className="space-y-2">
        <div className="space-y-1">
          <div className="flex justify-between text-xs">
            <span className="text-muted-foreground">Classes</span>
            <span className="font-mono text-foreground">{effectiveClasses}</span>
          </div>
          <div className="flex gap-1">
            {[2, 3, 4].map((c) => (
              <button
                key={c}
                disabled={binaryOnly && c > 2}
                title={binaryOnly && c > 2 ? "This generator always produces 2 classes" : undefined}
                onClick={() => setNClasses(c)}
                className={`flex-1 px-2 py-1 rounded text-[10px] font-medium transition-colors ${
                  effectiveClasses === c ? "bg-primary text-primary-foreground" : "bg-muted text-muted-foreground"
                } ${binaryOnly && c > 2 ? "opacity-40 cursor-not-allowed" : ""}`}
              >
                {c}
              </button>
            ))}
          </div>
          {binaryOnly && (
            <p className="text-[11px] text-muted-foreground">This generator always produces 2 classes.</p>
          )}
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-xs">
            <span className="text-muted-foreground">Samples</span>
            <span className="font-mono text-foreground">{nSamples}</span>
          </div>
          <input
            type="range"
            min={50}
            max={1000}
            step={50}
            value={nSamples}
            onChange={(e) => setNSamples(Number(e.target.value))}
            className="w-full"
          />
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-xs">
            <span className="text-muted-foreground">Noise</span>
            <span className="font-mono text-foreground">{noise.toFixed(1)}</span>
          </div>
          <input
            type="range"
            min={0}
            max={2}
            step={0.1}
            value={noise}
            onChange={(e) => setNoise(Number(e.target.value))}
            className="w-full"
          />
        </div>
      </div>

      {/* Preview */}
      <div className="flex justify-center">
        <canvas
          ref={canvasRef}
          width={220}
          height={220}
          className="border border-border rounded"
        />
      </div>

      {preview && !previewIsCurrent && <p className="text-[10px] text-muted-foreground" role="status">The controls changed. Generate again before using this preview.</p>}
      {loading && <div className="text-xs text-muted-foreground text-center animate-pulse">Generating...</div>}
      {status && <div className="text-[10px] text-muted-foreground" role="status">{status}</div>}
      {error && <div className="text-xs text-red-500" role="alert">{error}</div>}
      <button type="button" onClick={() => void fetchPreview()} disabled={loading} className="w-full px-3 py-2 rounded-md bg-primary text-primary-foreground text-xs font-medium disabled:opacity-50">{loading ? "Generating locally…" : "Generate locally"}</button>
      {loading && runHandleRef.current !== null && <button type="button" onClick={() => { cancelLocalExperiment(runHandleRef.current); runHandleRef.current = null; setLoading(false); setStatus("Local generation canceled."); }} className="w-full px-3 py-2 rounded-md border border-border text-xs text-muted-foreground">Cancel local generation</button>}

      {/* Actions */}
      <button
        onClick={() => {
          if (previewIsCurrent && preview) {
            onDatasetReady(preview.X, preview.y, `generated-${generator}`);
          }
        }}
        disabled={!previewIsCurrent || loading}
        className="w-full px-3 py-2 rounded-md bg-primary text-primary-foreground text-xs font-medium hover:bg-primary/90 disabled:opacity-50 transition-colors"
      >
        Use This Dataset
      </button>
    </div>
  );
}
