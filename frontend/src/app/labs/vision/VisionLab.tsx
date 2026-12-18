"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { JavaScriptRunCoordinator } from "@confluence/compute-core/javascript-run-coordinator";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import type { ExperimentEvent, JavaScriptRuntimeProvenance } from "@confluence/schemas/worker-contract";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import { CnnSection, DetectionSection } from "./CnnSection";
import { ImageUploadSection } from "./ImageUploadSection";
import { GradCamSection } from "./GradCamSection";
import { SegmentationSection } from "./SegmentationSection";
import { VitSection } from "./VitSection";
import { TrainedVitSection } from "./TrainedVitSection";
import { MultimodalSection } from "./MultimodalSection";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";
import {
  makeSyntheticGroundTruth,
  makeSyntheticImage,
  VISION_EXPERIMENT_CONTENT_VERSION,
  VISION_KERNELS,
  type BinaryMask,
  type FeatureMap,
  type GrayImage,
  type SegmentationMetrics,
  type VisionKernelName,
  type VisionExperimentResult,
} from "@confluence/vision-core/image-ops";

type VisionPreviewResult = VisionExperimentResult;

const CONV_TEX = "\\mathrm{output}[y,x]=\\sum_{i,j}\\mathrm{image}[y\\cdot s+i,\\;x\\cdot s+j]\\cdot\\mathrm{kernel}[i,j]";
const IOU_TEX = "\\mathrm{IoU}=\\frac{TP}{TP+FP+FN},\\qquad \\mathrm{Dice}=\\frac{2TP}{2TP+FP+FN}";
type MapGroup = "response" | "relu" | "pooled";

function isVisionPreviewResult(value: unknown, stride: number): value is VisionPreviewResult {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  if (Object.getPrototypeOf(result) !== Object.prototype || Object.keys(result).length !== 8
    || !["image", "truth", "rawFeature", "activated", "pooled", "mask", "metrics", "components"].every((key) => Object.hasOwn(result, key))) return false;
  const isGrid = (grid: unknown, width: number, height: number, binary = false): boolean => {
    if (!grid || typeof grid !== "object" || Array.isArray(grid)) return false;
    const candidate = grid as Record<string, unknown>;
    return candidate.width === width && candidate.height === height && Array.isArray(candidate.pixels)
      && candidate.pixels.length === width * height
      && candidate.pixels.every((cell) => typeof cell === "number" && Number.isFinite(cell)
        && (!binary || cell === 0 || cell === 1));
  };
  const featureWidth = Math.floor((9 - 3) / stride) + 1;
  const pooledWidth = Math.floor((featureWidth - 2) / 2) + 1;
  const metrics = result.metrics as Record<string, unknown> | null;
  if (!(isGrid(result.image, 9, 9) && isGrid(result.truth, 9, 9, true)
    && isGrid(result.rawFeature, featureWidth, featureWidth)
    && isGrid(result.activated, featureWidth, featureWidth)
    && isGrid(result.pooled, pooledWidth, pooledWidth)
    && isGrid(result.mask, 9, 9, true)
    && Boolean(metrics && ["truePositive", "falsePositive", "falseNegative", "trueNegative", "pixelAccuracy"]
      .every((key) => typeof metrics[key] === "number" && Number.isFinite(metrics[key])))
    && Boolean(metrics && ["iou", "dice"].every((key) => metrics[key] === null
      || (typeof metrics[key] === "number" && Number.isFinite(metrics[key]) && metrics[key] >= 0 && metrics[key] <= 1)))
    && Array.isArray(result.components) && result.components.every((box) => {
      if (!box || typeof box !== "object" || Array.isArray(box)) return false;
      const item = box as Record<string, unknown>;
      return Number.isInteger(item.xMin) && Number.isInteger(item.yMin)
        && Number.isInteger(item.xMaxExclusive) && Number.isInteger(item.yMaxExclusive)
        && Number.isInteger(item.area) && (item.xMin as number) >= 0 && (item.yMin as number) >= 0
        && (item.xMaxExclusive as number) <= 9 && (item.yMaxExclusive as number) <= 9 && (item.area as number) > 0;
    }))) return false;

  const image = result.image as GrayImage;
  const truth = result.truth as BinaryMask;
  const mask = result.mask as BinaryMask;
  const rawFeature = result.rawFeature as FeatureMap;
  const activated = result.activated as FeatureMap;
  const metricValues = metrics as unknown as SegmentationMetrics;
  if (image.pixels.some((pixel) => pixel < 0 || pixel > 255)
    || activated.pixels.some((pixel, index) => pixel !== Math.max(0, rawFeature.pixels[index]))
    || ![metricValues.truePositive, metricValues.falsePositive, metricValues.falseNegative, metricValues.trueNegative]
      .every((count) => Number.isInteger(count) && count >= 0)
    || metricValues.truePositive + metricValues.falsePositive + metricValues.falseNegative + metricValues.trueNegative !== 81
    || metricValues.pixelAccuracy < 0 || metricValues.pixelAccuracy > 1) return false;
  let correct = 0;
  let expectedTruePositive = 0;
  let expectedFalsePositive = 0;
  let expectedFalseNegative = 0;
  for (let index = 0; index < 81; index += 1) {
    if (truth.pixels[index] === mask.pixels[index]) correct += 1;
    if (truth.pixels[index] === 1 && mask.pixels[index] === 1) expectedTruePositive += 1;
    if (truth.pixels[index] === 0 && mask.pixels[index] === 1) expectedFalsePositive += 1;
    if (truth.pixels[index] === 1 && mask.pixels[index] === 0) expectedFalseNegative += 1;
  }
  const union = expectedTruePositive + expectedFalsePositive + expectedFalseNegative;
  const diceDenominator = 2 * expectedTruePositive + expectedFalsePositive + expectedFalseNegative;
  return metricValues.truePositive === expectedTruePositive
    && metricValues.falsePositive === expectedFalsePositive
    && metricValues.falseNegative === expectedFalseNegative
    && metricValues.trueNegative === 81 - expectedTruePositive - expectedFalsePositive - expectedFalseNegative
    && Math.abs(metricValues.pixelAccuracy - correct / 81) < 1e-12
    && metricValues.iou === (union === 0 ? null : expectedTruePositive / union)
    && metricValues.dice === (diceDenominator === 0 ? null : 2 * expectedTruePositive / diceDenominator);
}

function formatNumber(value: number): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}

function signedColor(value: number, maximum: number): string {
  if (Math.abs(value) < 1e-9 || maximum === 0) return "#f4f5f7";
  const strength = Math.round(45 + 190 * Math.min(1, Math.abs(value) / maximum));
  return value >= 0 ? `rgb(255, ${255 - strength}, ${255 - strength})` : `rgb(${255 - strength}, ${255 - strength}, 255)`;
}

function ScalarGrid({
  title,
  width,
  height,
  values,
  kind,
  selectedIndex,
  onSelect,
  dimmed = false,
}: {
  title: string;
  width: number;
  height: number;
  values: number[];
  kind: "signed" | "activation" | "mask";
  selectedIndex?: number;
  onSelect?: (index: number) => void;
  dimmed?: boolean;
}) {
  const maxAbs = Math.max(0, ...values.map((value) => Math.abs(value)));
  return (
    <section className="map-panel" aria-label={title} style={dimmed ? { opacity: 0.35 } : undefined}>
      <h3>{title}</h3>
      <div className="pixel-grid" role="grid" aria-label={`${title}, ${height} rows by ${width} columns`} style={{ gridTemplateColumns: `repeat(${width}, minmax(2rem, 1fr))` }}>
        {values.map((value, index) => {
          const background = kind === "signed" ? signedColor(value, maxAbs)
            : kind === "activation" ? signedColor(value, Math.max(1, maxAbs))
              : value === 1 ? "#a7f3d0" : "#f4f5f7";
          const row = Math.floor(index / width);
          const column = index % width;
          const style = { backgroundColor: background };
          return onSelect ? (
            <button
              type="button"
              className={`pixel ${selectedIndex === index ? "selected" : ""}`}
              style={style}
              key={`${index}-${value}`}
              onClick={() => onSelect(index)}
              aria-pressed={selectedIndex === index}
              aria-label={`${title}, row ${row + 1}, column ${column + 1}, value ${formatNumber(value)}`}
            >
              {formatNumber(value)}
            </button>
          ) : (
            <span className="pixel" style={style} key={`${index}-${value}`} role="gridcell" aria-label={`Row ${row + 1}, column ${column + 1}, value ${formatNumber(value)}`}>
              {formatNumber(value)}
            </span>
          );
        })}
      </div>
      <p className="legend">{kind === "signed" ? "Red: positive response · blue: negative response" : kind === "mask" ? "Green: predicted foreground · gray: background" : "Activation values after ReLU"}</p>
    </section>
  );
}

export default function VisionLab() {
  const image = useMemo(() => makeSyntheticImage(), []);
  const truth = useMemo(() => makeSyntheticGroundTruth(), []);
  const [kernelName, setKernelName] = useState<VisionKernelName>("edge-x");
  const [stride, setStride] = useState(1);
  const [threshold, setThreshold] = useState(128);
  const [selectedIndex, setSelectedIndex] = useState(22);
  const [playing, setPlaying] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [preview, setPreview] = useState<VisionPreviewResult | null>(null);
  const [computeStatus, setComputeStatus] = useState("Starting the local vision worker…");
  const [computeError, setComputeError] = useState("");
  const [provenance, setProvenance] = useState<JavaScriptRuntimeProvenance | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [retryCounter, setRetryCounter] = useState(0);
  const [completedRun, setCompletedRun] = useState<{ runId: string; completedAt: string; requestKey: string } | null>(null);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  const runIdRef = useRef<string | null>(null);
  const generationRef = useRef(0);
  const requestConfig = useMemo(() => ({ operation: "preview" as const, kernel: kernelName, stride: stride as 1 | 2, threshold }), [kernelName, stride, threshold]);
  const requestKey = JSON.stringify(requestConfig);
  const attemptKey = JSON.stringify({ requestKey, retryCounter });
  const [prediction, setPrediction] = useState<"high" | "mid" | "low" | "undefined" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [activeMap, setActiveMap] = useState<MapGroup | null>(null);
  const toggleMap = (group: MapGroup) => setActiveMap((current) => (current === group ? null : group));
  const equationHtml = useMemo(() => ({
    conv: katex.renderToString(CONV_TEX, { throwOnError: false }),
    iou: katex.renderToString(IOU_TEX, { throwOnError: false }),
  }), []);
  useEffect(() => { setPredictionChecked(false); }, [requestKey]);

  useEffect(() => {
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setReducedMotion(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  useEffect(() => {
    const generation = ++generationRef.current;
    if (runIdRef.current) void coordinatorRef.current?.cancel(runIdRef.current);
    setPreview(null);
    setProvenance(null);
    setComputeEstimate(null);
    setCompletedRun(null);
    setComputeError("");
    setComputeStatus("Checking the fixed synthetic-image request…");
    const coordinator = coordinatorRef.current ?? (coordinatorRef.current = new JavaScriptRunCoordinator({
      "computer-vision": () => new Worker(new URL("./vision.worker.ts", import.meta.url), { type: "module", name: "confluence-vision-lab" }),
    }));
    const run = coordinator.start<VisionPreviewResult>("computer-vision", requestConfig, (event: ExperimentEvent) => {
      if (generation !== generationRef.current) return;
      if (event.type === "queued") setComputeStatus(event.message);
      if (event.type === "started") setComputeStatus("Convolution, activation, pooling and segmentation are running in a dedicated local worker.");
    }, (estimate) => {
      if (generation === generationRef.current) setComputeEstimate(estimate);
    });
    runIdRef.current = run.runId;
    void run.promise.then(({ result, provenance: runProvenance, completedAt }) => {
      if (generation !== generationRef.current) return;
      if (!isVisionPreviewResult(result, stride)) throw new Error("The vision worker returned an invalid image, feature-map, or segmentation result.");
      setPreview(result);
      setProvenance(runProvenance);
      setCompletedRun({ runId: run.runId, completedAt, requestKey: attemptKey });
      setComputeStatus(`Computed on the fixed 9×9 fixture${runProvenance.worker_elapsed_ms !== undefined ? ` in ${runProvenance.worker_elapsed_ms} ms` : ""}. Device-specific estimates are not measured.`);
    }).catch((error: unknown) => {
      if (generation === generationRef.current && !(error instanceof DOMException && error.name === "AbortError")) {
        setComputeError(error instanceof Error ? error.message : "The vision preview could not be computed.");
        setComputeStatus("Local vision computation failed.");
      }
    }).finally(() => {
      if (generation === generationRef.current && runIdRef.current === run.runId) runIdRef.current = null;
    });
    const generationRefAtCleanup = generationRef;
    return () => {
      if (generationRefAtCleanup.current === generation) generationRefAtCleanup.current++;
      if (runIdRef.current === run.runId) runIdRef.current = null;
      void coordinatorRef.current?.cancel(run.runId);
    };
  }, [requestConfig, attemptKey, stride]);

  useEffect(() => {
    if (!preview || !playing || reducedMotion) return;
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") {
        setSelectedIndex((current) => (current + 1) % preview.rawFeature.pixels.length);
      }
    }, 420);
    return () => window.clearInterval(timer);
  }, [playing, reducedMotion, preview]);

  useEffect(() => {
    if (preview) setSelectedIndex((index) => Math.min(index, preview.rawFeature.pixels.length - 1));
  }, [preview]);

  const togglePlayback = () => {
    if (!preview) return;
    if (reducedMotion) {
      setSelectedIndex((index) => (index + 1) % preview.rawFeature.pixels.length);
      return;
    }
    setPlaying((value) => !value);
  };

  if (!preview) return <main className="mx-auto min-h-[60vh] max-w-5xl px-5 py-16 text-foreground" aria-busy={!computeError}>
    <p className="font-mono text-xs font-bold uppercase tracking-[0.18em] text-muted-foreground">P5 · Computer vision · local deterministic computation</p>
    <h1 className="mt-3 text-4xl font-semibold tracking-tight">From pixels to features</h1>
    <p className="mt-4 max-w-2xl text-sm leading-6" role={computeError ? "alert" : "status"}>{computeError || computeStatus}</p>
    <p className="mt-5 max-w-2xl rounded-lg border border-border bg-card p-4 text-sm leading-6">This lab uses a fixed 9×9 synthetic image. Its existing convolution and segmentation kernels run locally in a dedicated worker.</p>
    {computeError && <button className="mt-4 rounded-md border border-border px-4 py-2 text-sm font-medium" type="button" onClick={() => setRetryCounter((value) => value + 1)}>Retry local computation</button>}
  </main>;

  const rawFeature = preview.rawFeature;
  const activated = preview.activated;
  const pooled = preview.pooled;
  const mask = preview.mask;
  const metrics = preview.metrics;
  const components = preview.components;
  const kernel = VISION_KERNELS[kernelName];
  const activeCell = Math.min(selectedIndex, rawFeature.pixels.length - 1);
  const outputX = activeCell % rawFeature.width;
  const outputY = Math.floor(activeCell / rawFeature.width);
  const sourceX = outputX * stride;
  const sourceY = outputY * stride;
  const sourcePatch = Array.from({ length: 3 }, (_, row) => Array.from({ length: 3 }, (_, column) => image.pixels[(sourceY + row) * image.width + sourceX + column]));
  const activeComponent = components[0];

  const displayedBoxes = components.length
    ? components.map((box, index) => `#${index + 1}: x=[${box.xMin}, ${box.xMaxExclusive}), y=[${box.yMin}, ${box.yMaxExclusive}), area ${box.area} px`).join(" · ")
    : "No foreground components at this threshold.";

  const actualIouBand: "high" | "mid" | "low" | "undefined" = metrics.iou === null ? "undefined" : metrics.iou >= 0.5 ? "high" : metrics.iou >= 0.2 ? "mid" : "low";
  const exportPython = () => {
    const rows = Array.from({ length: image.height }, (_, row) => image.pixels.slice(row * image.width, (row + 1) * image.width));
    const lines = [
      "# Recompute the valid cross-correlation feature map in plain Python and compare with the lesson.",
      `image = [${rows.map((row) => `[${row.join(", ")}]`).join(", ")}]`,
      `kernel = [${kernel.values.map((row) => `[${row.map((value) => formatNumber(value)).join(", ")}]`).join(", ")}]`,
      `stride = ${stride}`,
      "feature = []",
      "for y in range((len(image) - 3) // stride + 1):",
      "    row = []",
      "    for x in range((len(image[0]) - 3) // stride + 1):",
      "        total = 0.0",
      "        for i in range(3):",
      "            for j in range(3):",
      "                total += image[y * stride + i][x * stride + j] * kernel[i][j]",
      "        row.append(total)",
      "    feature.append(row)",
      `lesson_sum = ${rawFeature.pixels.reduce((total, value) => total + value, 0).toFixed(4)}`,
      "print(f\"feature sum recomputed={sum(sum(r) for r in feature):.4f} lesson computed: {lesson_sum:.4f}\")",
      `print(f"threshold in lesson controls: {threshold} (segmentation recomputed by the worker)")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "vision-convolution-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  return (
    <main className="vision-lab">
      <style jsx>{`
        .vision-lab { max-width: 1180px; margin: 0 auto; padding: 2.25rem 1.25rem 4rem; color: #172033; }
        .eyebrow { color: #486581; font: 700 .74rem/1.4 ui-monospace, monospace; letter-spacing: .12em; text-transform: uppercase; }
        h1 { font-size: clamp(2rem, 5vw, 3.4rem); line-height: 1.05; margin: .55rem 0 1rem; letter-spacing: -.04em; }
        h2 { margin: 0 0 .7rem; font-size: 1.2rem; }
        h3 { margin: 0 0 .75rem; font-size: 1rem; }
        p { line-height: 1.55; }
        .intro { max-width: 780px; color: #425466; }
        .provenance, .card { background: #fff; border: 1px solid #d9e2ec; border-radius: 14px; padding: 1rem; }
        .provenance { border-left: 4px solid #2f855a; margin: 1.2rem 0 1.5rem; }
        .grid { display: grid; gap: 1rem; grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr)); }
        .controls { display: flex; flex-wrap: wrap; align-items: end; gap: .8rem 1rem; margin: 1rem 0; }
        label { display: grid; gap: .35rem; font-weight: 650; font-size: .88rem; }
        select, input[type=range], button { font: inherit; }
        select, .action { min-height: 2.5rem; border: 1px solid #829ab1; border-radius: 8px; padding: .45rem .7rem; color: #102a43; background: white; }
        .action { cursor: pointer; font-weight: 650; }
        .action:focus-visible, select:focus-visible, input:focus-visible, .pixel:focus-visible { outline: 3px solid #2b6cb0; outline-offset: 2px; }
        input[type=range] { min-width: 170px; accent-color: #2f855a; }
        .map-panel { min-width: 0; }
        .pixel-grid { display: grid; gap: 2px; width: min(100%, 410px); }
        .pixel { display: grid; place-items: center; min-width: 0; aspect-ratio: 1; padding: 0; border: 1px solid #bcccdc; border-radius: 3px; color: #102a43; font: 600 .68rem/1 ui-monospace, monospace; overflow: hidden; }
        button.pixel { cursor: pointer; }
        .pixel.selected { outline: 3px solid #1f2937; outline-offset: 0; z-index: 1; }
        .source-cell.patch { box-shadow: inset 0 0 0 2px #f6ad55; }
        .legend, .small { color: #52606d; font-size: .83rem; }
        .metric-row { display: flex; flex-wrap: wrap; gap: .6rem; margin: .8rem 0; }
        .metric { border-radius: 999px; padding: .35rem .65rem; background: #edf2f7; font: 650 .84rem/1.4 ui-monospace, monospace; }
        .patch-table { border-collapse: collapse; font: .8rem ui-monospace, monospace; }
        .patch-table td { min-width: 2.4rem; text-align: center; border: 1px solid #bcccdc; padding: .35rem; }
        .kernel-table { border-collapse: collapse; font: .8rem ui-monospace, monospace; }
        .kernel-table td { text-align: center; border: 1px solid #bcccdc; padding: .35rem .55rem; }
        .callout { background: #f0f4f8; border-radius: 10px; padding: .8rem 1rem; }
        .math { font-family: ui-monospace, monospace; overflow-wrap: anywhere; }
        .bbox { color: #22543d; }
        @media (prefers-reduced-motion: reduce) { *, *::before, *::after { scroll-behavior: auto !important; animation-duration: .01ms !important; transition-duration: .01ms !important; } }
      `}</style>

      <p className="eyebrow">P5 · Computer vision · local deterministic computation</p>
      <h1>From pixels to features</h1>
      <p className="intro">Choose a small image kernel, follow its dot product over the pixel grid, then threshold the same image into a mask and measure the result against known labels. This is image processing on a synthetic fixture, not a trained CNN or model prediction.</p>
      <p className="small" role="status">{computeStatus} · provenance: {provenance?.engine ?? "unavailable"}, {provenance?.algorithm ?? "unavailable"}{completedRun ? ` · run ${completedRun.runId} · completed ${completedRun.completedAt}` : ""}.</p>
      {computeEstimate && <ComputeEstimateNote estimate={computeEstimate} />}
      <div className="provenance"><strong>Data source:</strong> generated in code as a 9×9 grayscale image. Background = 12, dim 5×5 halo = 96, bright 3×3 object = 210; ground truth marks only the bright 3×3 region. This fixed fixture uses no upload, camera, external asset, model, or network request; the separate image-upload section below handles user files locally with explicit consent.</div>
      {completedRun?.requestKey === attemptKey && preview && provenance && <section aria-label="Save this vision run" className="provenance">
        <p className="small">Saving stores the fixed fixture’s pixel maps and this kernel, stride, and threshold result only in this browser&apos;s local workspace. Nothing is uploaded.</p>
        <button className="action" type="button" onClick={exportPython}>Export Python</button>
        <SaveGuestLabArtifactButton title="Computer vision" buildEnvelope={() => createRunArtifactEnvelope({
          run_id: completedRun.runId,
          module_id: "computer-vision",
          execution_mode: "live-local",
          created_at: completedRun.completedAt,
          engine_id: "JavaScriptEngine",
          provenance: provenance as unknown as Record<string, unknown>,
          config_field: "config",
          payload: {
            config: { contentVersion: VISION_EXPERIMENT_CONTENT_VERSION, ...requestConfig },
            result: preview as unknown as Record<string, unknown>,
          },
        })} />
      </section>}

      <section className="card" aria-labelledby="predict-title">
        <h2 id="predict-title">Predict before you tune</h2>
        <p>For the current kernel, stride, and threshold, predict the segmentation quality band: IoU at least 0.5, between 0.2 and 0.5, under 0.2, or undefined because the union is empty. The check grades against the measured IoU in section 2. Changing kernel, stride, or threshold resets your prediction.</p>
        <div className="controls" role="group" aria-label="IoU prediction">
          {([["high", "IoU ≥ 0.5"], ["mid", "IoU 0.2–0.5"], ["low", "IoU < 0.2"], ["undefined", "undefined (empty union)"]] as const).map(([option, label]) => (
            <button key={option} className="action" type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} style={prediction === option ? { background: "#102a43", color: "#fff" } : undefined}>{label}</button>
          ))}
          <button className="action" type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction}>Check prediction</button>
        </div>
        {predictionChecked && (
          <p role="status">{prediction === actualIouBand
            ? `Correct: measured IoU is ${metrics.iou === null ? "undefined (empty union)" : metrics.iou.toFixed(3)} at threshold ${threshold} (TP ${metrics.truePositive} · FP ${metrics.falsePositive} · FN ${metrics.falseNegative}).`
            : `Not this time: measured IoU is ${metrics.iou === null ? "undefined (empty union)" : metrics.iou.toFixed(3)} at threshold ${threshold}. Compare the predicted and reference masks cell by cell — the disagreeing region is exactly FP+FN.`}</p>
        )}
        <ol className="small" style={{ marginBottom: 0 }}>
          <li><strong>1. Convolve and pool</strong> — the kernel dot product becomes a feature map; ReLU and max pooling shrink it (section 1).</li>
          <li><strong>2. Threshold and measure</strong> — the same pixels become a mask scored against known labels (section 2).</li>
          <li><strong>3. Learn below</strong> — CNN, detection, segmentation, ViT, and multimodal sections after the classical pipeline.</li>
        </ol>
      </section>

      <section className="card" aria-labelledby="convolution-title">
        <h2 id="convolution-title">1. Convolution and pooling</h2>
        <div className="controls">
          <label>Kernel
            <select value={kernelName} onChange={(event) => { setKernelName(event.target.value as VisionKernelName); setPlaying(false); }}>
              {Object.entries(VISION_KERNELS).map(([key, value]) => <option key={key} value={key}>{value.title}</option>)}
            </select>
          </label>
          <label>Stride
            <select value={stride} onChange={(event) => { setStride(Number(event.target.value)); setPlaying(false); }}>
              <option value={1}>1 pixel</option><option value={2}>2 pixels</option>
            </select>
          </label>
          <button className="action" type="button" onClick={togglePlayback}>{reducedMotion ? "Next patch" : playing ? "Pause steps" : "Play patch steps"}</button>
          <span className="small">{playing ? "Playback pauses when this tab is hidden." : reducedMotion ? "Reduced motion is on; use Next patch to step manually." : "Select a feature cell or play the kernel path."}</span>
        </div>
        <div className="controls" role="group" aria-label="Highlight a feature map">
          <span className="small" style={{ fontWeight: 650 }}>Highlight map:</span>
          {([["response", "convolution response"], ["relu", "ReLU"], ["pooled", "pooled"]] as const).map(([group, label]) => (
            <button key={group} className="action" type="button" aria-pressed={activeMap === group} onClick={() => toggleMap(group)} style={activeMap === group ? { background: "#102a43", color: "#fff" } : undefined}>{label}</button>
          ))}
        </div>
        <div className="grid">
          <section className="map-panel">
            <h3>Input image · 9×9 pixels</h3>
            <div className="pixel-grid" role="grid" aria-label="Synthetic grayscale input image, 9 rows by 9 columns" style={{ gridTemplateColumns: `repeat(${image.width}, minmax(2rem, 1fr))` }}>
              {image.pixels.map((value, index) => {
                const row = Math.floor(index / image.width);
                const column = index % image.width;
                const isPatch = row >= sourceY && row < sourceY + 3 && column >= sourceX && column < sourceX + 3;
                return <span key={index} className={`pixel source-cell ${isPatch ? "patch" : ""}`} style={{ backgroundColor: `rgb(${value}, ${value}, ${value})`, color: value < 128 ? "#ffffff" : "#102a43" }} role="gridcell" aria-label={`Row ${row + 1}, column ${column + 1}, grayscale ${value}${isPatch ? ", selected kernel patch" : ""}`}>{value}</span>;
              })}
            </div>
            <p className="legend">Scale: 0 = black, 255 = white. Gold outline marks the selected 3×3 input patch.</p>
          </section>
          <section className="map-panel">
            <h3>Kernel weights · 3×3</h3>
            <table className="kernel-table" aria-label={`${kernel.title} kernel values`}><tbody>{kernel.values.map((row, rowIndex) => <tr key={rowIndex}>{row.map((value, columnIndex) => <td key={columnIndex}>{formatNumber(value)}</td>)}</tr>)}</tbody></table>
            <p className="small">One scalar output is the sum of input-pixel × kernel-weight products. Padding: valid (no artificial border pixels); dilation: 1.</p>
            <h3>Selected dot product</h3>
            <table className="patch-table"><caption className="small">Input patch values; result = {formatNumber(rawFeature.pixels[activeCell])}</caption><tbody>{sourcePatch.map((row, rowIndex) => <tr key={rowIndex}>{row.map((value, columnIndex) => <td key={columnIndex}>{value} × {formatNumber(kernel.values[rowIndex][columnIndex])}</td>)}</tr>)}</tbody></table>
            <p className="small"><span role="math" aria-label="convolution output formula" dangerouslySetInnerHTML={{ __html: equationHtml.conv }} /> with stride s = {stride} (selected output [{outputY}, {outputX}] reads input rows {sourceY}–{sourceY + 2}, cols {sourceX}–{sourceX + 2}).</p>
          </section>
          <ScalarGrid title={`Convolution response · ${rawFeature.width}×${rawFeature.height}`} width={rawFeature.width} height={rawFeature.height} values={rawFeature.pixels} kind="signed" selectedIndex={activeCell} onSelect={(index) => { setSelectedIndex(index); setPlaying(false); }} dimmed={activeMap !== null && activeMap !== "response"} />
          <ScalarGrid title="ReLU feature map" width={activated.width} height={activated.height} values={activated.pixels} kind="activation" dimmed={activeMap !== null && activeMap !== "relu"} />
          <ScalarGrid title={`2×2 max pool · ${pooled.width}×${pooled.height}`} width={pooled.width} height={pooled.height} values={pooled.pixels} kind="activation" dimmed={activeMap !== null && activeMap !== "pooled"} />
        </div>
        <p className="callout"><strong>Shape rule:</strong> valid convolution with kernel 3, dilation 1 and stride {stride} gives floor((9 − 3) / {stride}) + 1 = {rawFeature.width} positions per side. ReLU is max(0, x). Max pooling retains the largest activation in each non-overlapping 2×2 window.</p>
      </section>

      <section className="card" aria-labelledby="segmentation-title" style={{ marginTop: "1rem" }}>
        <h2 id="segmentation-title">2. Threshold segmentation and detection</h2>
        <p className="intro">Thresholding marks pixels with intensity ≥ threshold as foreground. Metrics compare this computed mask with the fixture’s hand-authored 3×3 ground-truth mask.</p>
        <div className="controls"><label htmlFor="threshold">Intensity threshold: {threshold}</label><input id="threshold" type="range" min="0" max="255" value={threshold} onChange={(event) => setThreshold(Number(event.target.value))} /><button className="action" type="button" onClick={() => setThreshold(128)}>Reset threshold</button></div>
        <div className="metric-row" aria-label="Segmentation metrics">
          <span className="metric">Pixel accuracy {metrics.pixelAccuracy.toFixed(3)}</span>
          <span className="metric">IoU {metrics.iou === null ? "not defined (empty union)" : metrics.iou.toFixed(3)}</span>
          <span className="metric">Dice {metrics.dice === null ? "not defined (empty masks)" : metrics.dice.toFixed(3)}</span>
          <span className="metric">TP {metrics.truePositive} · FP {metrics.falsePositive} · FN {metrics.falseNegative} · TN {metrics.trueNegative}</span>
        </div>
        <div className="grid">
          <ScalarGrid title={`Predicted mask · threshold ${threshold}`} width={mask.width} height={mask.height} values={mask.pixels} kind="mask" />
          <ScalarGrid title="Reference mask · fixture labels" width={truth.width} height={truth.height} values={truth.pixels} kind="mask" />
        </div>
        <p className="callout"><span role="math" aria-label="IoU and Dice formulas" dangerouslySetInnerHTML={{ __html: equationHtml.iou }} /> — measured: IoU {metrics.iou === null ? "undefined for an empty union" : metrics.iou.toFixed(3)}, Dice {metrics.dice === null ? "undefined for empty masks" : metrics.dice.toFixed(3)}. Pixel accuracy can hide errors when background dominates, so inspect overlap and counts too.</p>
        <details className="callout">
          <summary style={{ cursor: "pointer", fontWeight: 650, fontSize: ".83rem" }}>Derivation (expandable): Dice from IoU, and why accuracy misleads here</summary>
          <p className="small">Write U = TP+FP+FN (the union) and S = 2TP+FP+FN = TP+U. Then Dice = 2TP/S and IoU = TP/U, so Dice = 2·IoU/(1+IoU): the two scores are a strictly increasing reparametrization of each other, which is why both are reported — Dice simply reads higher, and neither adds information beyond the same three counts. Pixel accuracy divides correct cells by all 81 cells; this fixture has only 9 foreground cells, so an all-background mask already scores 72/81 ≈ 0.889 while finding nothing (IoU = 0/|truth| = 0, or undefined when the union itself is empty). Overlap scores exist precisely to stop the dominant background class from hiding a missed object. Note also the convention in section 1: the kernel is applied as written (cross-correlation, no flip); libraries that flip the kernel compute the true convolution, so a “convolution” number is only comparable once the convention is named.</p>
        </details>
        <p className="bbox"><strong>4-connected component boxes:</strong> {displayedBoxes}</p>
        {activeComponent && <p className="small">Largest component’s half-open bounds are x=[{activeComponent.xMin}, {activeComponent.xMaxExclusive}), y=[{activeComponent.yMin}, {activeComponent.yMaxExclusive}). Bounds use pixel-edge coordinates; area is the exact number of foreground pixels.</p>}
      </section>

      <ImageUploadSection />
      <CnnSection />
      <GradCamSection />
      <DetectionSection />
      <SegmentationSection />
      <VitSection />
      <TrainedVitSection />
      <MultimodalSection />

      <section className="card" aria-labelledby="limitations-title" style={{ marginTop: "1rem" }}>
        <h2 id="limitations-title">What this slice demonstrates</h2>
        <p>All feature maps, masks, metric counts and boxes are recomputed from the displayed fixture and current controls. The synthetic labels make exact metric checks possible; they do not measure generalization.</p>
        <ul>
          <li>2D correlation is used: the kernel is applied as written, without flipping. Some libraries call this convolution; the convention is shown explicitly.</li>
          <li>Only grayscale valid-padding convolution, stride, dilation, ReLU, non-overlapping max pooling, binary thresholding and 4-connected components are implemented in the classical section above.</li>
          <li>The image-upload section accepts only constrained local PNG/JPEG/WebP files, validates signatures and dimensions before decoding, reports metadata marker types without reading values, and re-encodes the preview from decoded pixels so EXIF/XMP/ICC/text metadata is stripped; it demonstrates preprocessing only, with no inference. The CNN and segmentation sections below train small learned networks on seeded synthetic shapes with measured feature maps, occlusion sensitivity, localization maps, and validation IoU/Dice; the detection section isolates IoU/NMS geometry on an authored fixture; the first ViT section exercises untrained patch-embedding/attention mechanics, while the trained-ViT section trains a small transformer from scratch in-browser on the same synthetic fixture with measured CLS attention and held-out accuracy; the multimodal section retrieves by authored feature alignment, not a trained dual encoder. No pretrained model inference on uploaded photos is implied.</li>
          <li>Color heatmaps have exact values and accessible text labels; selecting a response links it to the source patch. The textual tables remain available when color or motion is unavailable.</li>
        </ul>
      </section>

      <p className="small" style={{ marginTop: "1rem" }}>Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass: KaTeX convolution/IoU formulas, IoU-band prediction, step strip, expandable Dice-from-IoU derivation, feature-map highlighting, Python recompute export) · live computation uses only the current browser page. Experiment version {VISION_EXPERIMENT_CONTENT_VERSION} is recorded in saved runs.</p>
      <nav aria-label="Next concept" style={{ marginTop: "1rem", borderTop: "1px solid #d9e2ec", paddingTop: "1rem" }}>
        <h2 style={{ margin: "0 0 .4rem", fontSize: "1rem" }}>Next concept</h2>
        <p style={{ margin: 0 }}><a href="/labs/generative" style={{ fontWeight: 650, color: "#22543d", textUnderlineOffset: 3 }}>Next: generative models over pixels</a> — this page reads structure out of pixels; the diffusion lab runs the arrow backwards, turning noise into a distribution over images.</p>
      </nav>
    </main>
  );
}
