"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { resolveCssVarsInSvg } from "@confluence/visualization/colors";
import {
  MAX_UPLOAD_BYTES,
  MAX_UPLOAD_EDGE,
  MAX_UPLOAD_PIXELS,
  SUPPORTED_UPLOAD_MIME_TYPES,
  inspectImageBytes,
  preprocessGrayscale,
  rgbaToGrayscale,
  summarizeGrayscale,
  type ImageAugmentation,
  type ImageFitMode,
  type ImageNormalization,
  type InspectedImageBytes,
} from "@confluence/vision-core/image-upload-core";
import type { GrayImage } from "@confluence/vision-core/image-ops";

const LUMA_TEX = "Y=\\mathrm{round}(0.299R+0.587G+0.114B)";
const MINMAX_TEX = "x'=\\frac{x-\\min(x)}{\\max(x)-\\min(x)}";
const SVG_CELL = 14;

type PanelId = "source" | "processed" | "metadata";
type MeanBand = "dark" | "mid" | "bright";

interface LoadedImage {
  source: GrayImage;
  kind: "upload" | "built-in sample";
  format: string;
  width: number;
  height: number;
  byteLength: number;
  sanitizedBytes: number;
  sanitizedUrl: string;
  metadataMarkers: string[];
  sha256: string | null;
}

function canvasToPng(canvas: HTMLCanvasElement): Promise<{ url: string; bytes: number }> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error("The browser could not re-encode the decoded pixels as a sanitized PNG preview."));
        return;
      }
      resolve({ url: URL.createObjectURL(blob), bytes: blob.size });
    }, "image/png");
  });
}

function makePreviewCanvas(source: HTMLCanvasElement): HTMLCanvasElement {
  const scale = Math.min(1, 512 / Math.max(source.width, source.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(source.width * scale));
  canvas.height = Math.max(1, Math.round(source.height * scale));
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Canvas 2D is unavailable in this browser.");
  context.fillStyle = "#ffffff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas;
}

async function decodeImage(blob: Blob): Promise<HTMLCanvasElement> {
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Canvas 2D is unavailable in this browser.");
  if (typeof createImageBitmap === "function") {
    const bitmap = await createImageBitmap(blob, { imageOrientation: "from-image" } as ImageBitmapOptions);
    try {
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
      context.fillStyle = "#ffffff";
      context.fillRect(0, 0, canvas.width, canvas.height);
      context.drawImage(bitmap, 0, 0);
      return canvas;
    } finally {
      bitmap.close();
    }
  }
  const url = URL.createObjectURL(blob);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    if (!canvas.width || !canvas.height) throw new Error("The decoded image has no pixels.");
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(image, 0, 0);
    return canvas;
  } finally {
    URL.revokeObjectURL(url);
  }
}

function makeBuiltInSampleCanvas(): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = 32;
  canvas.height = 32;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Canvas 2D is unavailable in this browser.");
  context.fillStyle = "#f8f8f6";
  context.fillRect(0, 0, 32, 32);
  context.fillStyle = "#2563eb";
  context.fillRect(4, 4, 24, 6);
  context.fillStyle = "#dc2626";
  context.fillRect(4, 22, 24, 6);
  context.fillStyle = "#16a34a";
  context.fillRect(12, 12, 8, 8);
  context.fillStyle = "#111827";
  for (let index = 0; index < 32; index += 4) context.fillRect(index, index, 1, 1);
  return canvas;
}

export function ImageUploadSection() {
  const [consent, setConsent] = useState(false);
  const [loaded, setLoaded] = useState<LoadedImage | null>(null);
  const [sourceIdentity, setSourceIdentity] = useState("");
  const [targetSize, setTargetSize] = useState<16 | 32 | 64>(32);
  const [fit, setFit] = useState<ImageFitMode>("center-crop");
  const [normalization, setNormalization] = useState<ImageNormalization>("scale255");
  const [augmentation, setAugmentation] = useState<ImageAugmentation>("none");
  const [processing, setProcessing] = useState(false);
  const [status, setStatus] = useState("No image loaded. The fixed fixture above remains available without any upload.");
  const [error, setError] = useState("");
  const [prediction, setPrediction] = useState<MeanBand | "">("");
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [activePanel, setActivePanel] = useState<PanelId | null>(null);
  const [inspectedPixel, setInspectedPixel] = useState(0);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const previewUrlRef = useRef("");
  const loadSequenceRef = useRef(0);

  useEffect(() => {
    setPredictionChecked(false);
    setInspectedPixel(0);
  }, [sourceIdentity, targetSize, fit, normalization, augmentation]);

  useEffect(() => () => {
    loadSequenceRef.current += 1;
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    previewUrlRef.current = "";
  }, []);

  const equationHtml = useMemo(() => ({
    luma: katex.renderToString(LUMA_TEX, { throwOnError: false }),
    minmax: katex.renderToString(MINMAX_TEX, { throwOnError: false }),
  }), []);

  const config = useMemo(() => ({ targetSize, fit, normalization, augmentation }), [targetSize, fit, normalization, augmentation]);
  const processed = useMemo(
    () => (loaded ? preprocessGrayscale(loaded.source, config) : null),
    [loaded, config],
  );
  const sourceStats = useMemo(() => (loaded ? summarizeGrayscale(loaded.source) : null), [loaded]);
  const actualBand: MeanBand | null = !processed
    ? null
    : processed.outputStats.mean < 1 / 3 ? "dark" : processed.outputStats.mean > 2 / 3 ? "bright" : "mid";
  const clampedPixel = processed ? Math.min(inspectedPixel, processed.pixels.length - 1) : 0;
  const inspectedX = processed ? clampedPixel % processed.image.width : 0;
  const inspectedY = processed ? Math.floor(clampedPixel / processed.image.width) : 0;

  const commitLoaded = (next: LoadedImage, sequence: number) => {
    if (sequence !== loadSequenceRef.current) {
      URL.revokeObjectURL(next.sanitizedUrl);
      return false;
    }
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    previewUrlRef.current = next.sanitizedUrl;
    setLoaded(next);
    setSourceIdentity(`${next.kind}-${next.sha256 ?? "sample"}-${next.byteLength}-${sequence}`);
    setError("");
    return true;
  };

  const clearLoaded = (message: string) => {
    loadSequenceRef.current += 1;
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    previewUrlRef.current = "";
    setLoaded(null);
    setSourceIdentity("");
    setPrediction("");
    setPredictionChecked(false);
    setInspectedPixel(0);
    setStatus(message);
  };

  const loadBuiltInSample = async () => {
    if (processing) return;
    const sequence = ++loadSequenceRef.current;
    setProcessing(true);
    setError("");
    setStatus("Building the synthetic sample locally…");
    try {
      const canvas = makeBuiltInSampleCanvas();
      const context = canvas.getContext("2d");
      if (!context) throw new Error("Canvas 2D is unavailable in this browser.");
      const data = context.getImageData(0, 0, canvas.width, canvas.height).data;
      const source = rgbaToGrayscale({ width: canvas.width, height: canvas.height, data });
      const preview = await canvasToPng(makePreviewCanvas(canvas));
      const committed = commitLoaded({
        source,
        kind: "built-in sample",
        format: "synthetic RGBA canvas",
        width: canvas.width,
        height: canvas.height,
        byteLength: canvas.width * canvas.height * 4,
        sanitizedBytes: preview.bytes,
        sanitizedUrl: preview.url,
        metadataMarkers: [],
        sha256: null,
      }, sequence);
      if (committed) setStatus("Built-in synthetic sample loaded. No file was selected.");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The built-in sample could not be prepared.");
      setStatus("Sample preparation failed.");
    } finally {
      if (sequence === loadSequenceRef.current) setProcessing(false);
    }
  };

  const handleFile = async (file: File | undefined) => {
    if (!file) return;
    if (!consent) {
      setError("Confirm local-only processing before selecting a file.");
      return;
    }
    const sequence = ++loadSequenceRef.current;
    setProcessing(true);
    setError("");
    setStatus("Validating image signature and dimensions before decoding…");
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const inspected: InspectedImageBytes = inspectImageBytes(bytes, file.type);
      setStatus(`Signature accepted as ${inspected.format.toUpperCase()} (${inspected.width}×${inspected.height}). Decoding locally…`);
      const decoded = await decodeImage(file);
      if (decoded.width > MAX_UPLOAD_EDGE || decoded.height > MAX_UPLOAD_EDGE || decoded.width * decoded.height > MAX_UPLOAD_PIXELS) {
        throw new RangeError("Decoded dimensions exceed the upload budget after orientation handling.");
      }
      const context = decoded.getContext("2d");
      if (!context) throw new Error("Canvas 2D is unavailable in this browser.");
      const source = rgbaToGrayscale({
        width: decoded.width,
        height: decoded.height,
        data: context.getImageData(0, 0, decoded.width, decoded.height).data,
      });
      const preview = await canvasToPng(makePreviewCanvas(decoded));
      let sha256: string | null = null;
      if (globalThis.crypto?.subtle) {
        const digest = await globalThis.crypto.subtle.digest(
          "SHA-256",
          bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer,
        );
        sha256 = [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
      }
      const committed = commitLoaded({
        source,
        kind: "upload",
        format: inspected.format.toUpperCase(),
        width: decoded.width,
        height: decoded.height,
        byteLength: inspected.byteLength,
        sanitizedBytes: preview.bytes,
        sanitizedUrl: preview.url,
        metadataMarkers: inspected.metadataMarkers,
        sha256,
      }, sequence);
      if (committed) {
        setStatus(
          sha256
            ? "Image decoded, metadata-stripped preview created, and pixels preprocessed locally."
            : "Image decoded and preprocessed locally. SHA-256 was unavailable in this browser context.",
        );
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The selected image could not be processed safely.");
      setStatus("Image rejected or processing failed; the previous safe state was not replaced by a network request.");
    } finally {
      if (sequence === loadSequenceRef.current) setProcessing(false);
    }
  };

  const removeImage = () => {
    if (fileInputRef.current) fileInputRef.current.value = "";
    clearLoaded("Image removed from this page. The sanitized preview URL was revoked; nothing was saved by this section.");
  };

  const exportSvg = () => {
    const node = svgRef.current;
    if (!node || !processed) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", String(processed.image.width * SVG_CELL));
    clone.setAttribute("height", String(processed.image.height * SVG_CELL));
    const text = resolveCssVarsInSvg(new XMLSerializer().serializeToString(clone));
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "uploaded-image-preprocessed.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const exportPython = () => {
    if (!processed) return;
    const branch = normalization === "minmax"
      ? ["lo, hi = min(resized), max(resized)", "normalized = [0.0 for _ in resized] if lo == hi else [(x - lo) / (hi - lo) for x in resized]"]
      : ["normalized = [x / 255.0 for x in resized]"];
    const lines = [
      "# Recompute the displayed preprocessing statistics in plain Python.",
      "# Source bytes and embedded metadata are intentionally not exported.",
      `resized = [${processed.image.pixels.map((value) => Math.round(value)).join(", ")}]`,
      `width, height = ${processed.image.width}, ${processed.image.height}`,
      ...branch,
      "print(f\"shape = ({height}, {width}, 1) float32\")",
      "print(f\"output min = {min(normalized):.4f}, max = {max(normalized):.4f}\")",
      "print(f\"output mean = {sum(normalized) / len(normalized):.4f} (lesson computed: " + processed.outputStats.mean.toFixed(4) + ")\")",
      `print(f\"inspected pixel ({inspectedX}, {inspectedY}) = {processed.pixels[clampedPixel].toFixed(4)}\")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "image-preprocess-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  return (
    <section className="card" aria-labelledby="image-upload-title" style={{ marginTop: "1rem" }}>
      <h2 id="image-upload-title">Image upload and preprocessing · private, local, metadata-stripped</h2>
      <p>
        Load a small PNG, JPEG, or WebP image to inspect the preprocessing row from UPDATE §6.7: pixel channels, resize or
        center-crop, normalization, and a deterministic flip/invert augmentation. The file is accepted only after its
        signature and header dimensions pass hard caps. The browser then decodes it locally, applies EXIF orientation while
        decoding, and reads pixels from a canvas. The visible preview is a newly encoded PNG made from those decoded pixels,
        so source EXIF, XMP, ICC, and text chunks are not carried forward. This section performs preprocessing only: no
        classification, face recognition, sensitive-attribute inference, OCR, or location extraction.
      </p>

      <section aria-labelledby="image-upload-predict-title" className="mt-4 rounded-lg border border-border bg-background p-4">
        <h3 id="image-upload-predict-title" className="text-sm font-semibold">Predict before you preprocess</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          After loading an image and choosing a pipeline, predict the mean of the normalized output pixels. The check grades
          against the measured mean below. Loading another image or changing size, fit, normalization, or augmentation resets
          the prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Preprocessed mean prediction">
          <label className="text-sm text-muted-foreground" htmlFor="image-upload-prediction">Output mean will be
            <select
              id="image-upload-prediction"
              value={prediction}
              onChange={(event) => { setPrediction(event.target.value as MeanBand | ""); setPredictionChecked(false); }}
              className="ml-2 rounded-md border border-border bg-background px-2 py-1.5 text-foreground"
            >
              <option value="">Choose a band</option>
              <option value="dark">below 1/3 (dark)</option>
              <option value="mid">1/3 to 2/3 (mid)</option>
              <option value="bright">above 2/3 (bright)</option>
            </select>
          </label>
          <button
            type="button"
            onClick={() => setPredictionChecked(true)}
            disabled={!prediction || !actualBand}
            className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50"
          >
            Check prediction
          </button>
        </div>
        {predictionChecked && actualBand && processed && (
          <p role="status" className="mt-2 text-sm">
            {prediction === actualBand
              ? `Correct: measured normalized mean is ${processed.outputStats.mean.toFixed(4)} (${actualBand} band).`
              : `Not this time: measured normalized mean is ${processed.outputStats.mean.toFixed(4)} (${actualBand} band). Compare source and processed statistics before assuming the pipeline preserves brightness.`}
          </p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Validate signature</strong> — sniff PNG/JPEG/WebP magic bytes and caps before decode.</li>
          <li><strong className="text-foreground">2. Decode pixels only</strong> — apply orientation, sample RGBA, discard embedded metadata.</li>
          <li><strong className="text-foreground">3. Preprocess deterministically</strong> — crop/resize, augment, normalize to float32.</li>
        </ol>
        <details className="mt-3 rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
          <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): why validation and re-encoding strip metadata</summary>
          <p className="mt-2">
            File extensions and declared MIME types are attacker-controlled labels, so the first check reads magic bytes and
            format headers: PNG signatures, JPEG segment lengths and start-of-frame dimensions, or WebP RIFF chunk dimensions.
            Files over {MAX_UPLOAD_BYTES / (1024 * 1024)} MiB, over {MAX_UPLOAD_EDGE} pixels per side, or over{" "}
            {MAX_UPLOAD_PIXELS.toLocaleString()} pixels are rejected before decoding allocates the image. During decode, the
            selected pixels are drawn to a canvas; only RGBA channel values are sampled. A new PNG is encoded from that canvas
            for preview. JPEG APP1 EXIF/XMP segments, PNG eXIf/text chunks, and WebP EXIF/XMP chunks live outside the decoded
            pixel array and are not copied into the new PNG. The scan reports marker types only and never reads GPS, camera,
            timestamp, or device values. Grayscale uses <span role="math" aria-label="luminance formula" dangerouslySetInnerHTML={{ __html: equationHtml.luma }} /> after
            compositing alpha over white. Min-max normalization uses <span role="math" aria-label="min-max normalization" dangerouslySetInnerHTML={{ __html: equationHtml.minmax }} />;
            a constant resized image maps to all zeros rather than dividing by zero.
          </p>
        </details>
      </section>

      <div className="mt-4 rounded-lg border border-border bg-background p-4">
        <label className="flex items-start gap-2 text-sm">
          <input
            type="checkbox"
            checked={consent}
            onChange={(event) => setConsent(event.target.checked)}
            className="mt-0.5 accent-blue-600"
          />
          <span>I consent to process the selected image locally in this browser tab only. It must not be sent to a server or model provider by this section.</span>
        </label>
        <div className="mt-3 flex flex-wrap items-center gap-3">
          <input
            ref={fileInputRef}
            type="file"
            accept=".png,.jpg,.jpeg,.webp,image/png,image/jpeg,image/webp"
            disabled={!consent || processing}
            onChange={(event) => {
              const file = event.currentTarget.files?.[0];
              event.currentTarget.value = "";
              void handleFile(file);
            }}
            className="text-sm disabled:opacity-50"
            aria-describedby="image-upload-status"
          />
          <button
            type="button"
            onClick={() => void loadBuiltInSample()}
            disabled={processing}
            className="rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary disabled:opacity-50"
          >
            Load built-in sample
          </button>
          {loaded && (
            <button
              type="button"
              onClick={removeImage}
              disabled={processing}
              className="rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary disabled:opacity-50"
            >
              Remove image
            </button>
          )}
        </div>
        <p id="image-upload-status" role="status" aria-live="polite" className="mt-2 text-xs text-muted-foreground">{status}</p>
        <p className="mt-1 text-xs leading-5 text-muted-foreground">
          Accepted signatures: PNG, JPEG, WebP. Limits: {MAX_UPLOAD_BYTES / (1024 * 1024)} MiB, {MAX_UPLOAD_EDGE}×{MAX_UPLOAD_EDGE} px,
          {(MAX_UPLOAD_PIXELS / 1_000_000).toFixed(2)} megapixels. SVG, GIF, TIFF, AVIF, archives, and executables are rejected in this slice.
        </p>
        {error && <p role="alert" className="mt-2 text-sm text-red-700">{error}</p>}
      </div>

      <div className="mt-4 flex flex-wrap items-end gap-4">
        <label className="text-sm">
          <span className="text-muted-foreground">Target size</span>
          <select aria-label="Preprocessing target size" value={targetSize} onChange={(event) => setTargetSize(Number(event.target.value) as 16 | 32 | 64)} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            {[16, 32, 64].map((value) => <option key={value} value={value}>{value}×{value}</option>)}
          </select>
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Fit</span>
          <select aria-label="Preprocessing fit" value={fit} onChange={(event) => setFit(event.target.value as ImageFitMode)} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            <option value="center-crop">center-crop square</option>
            <option value="squash">squash resize</option>
          </select>
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Normalization</span>
          <select aria-label="Preprocessing normalization" value={normalization} onChange={(event) => setNormalization(event.target.value as ImageNormalization)} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            <option value="scale255">scale by 255</option>
            <option value="minmax">min-max</option>
          </select>
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Augmentation</span>
          <select aria-label="Preprocessing augmentation" value={augmentation} onChange={(event) => setAugmentation(event.target.value as ImageAugmentation)} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            <option value="none">none</option>
            <option value="flip-horizontal">flip horizontally</option>
            <option value="invert">invert</option>
          </select>
        </label>
      </div>

      {loaded && (
        <div className="mt-4 flex flex-wrap items-center gap-2 text-xs text-muted-foreground" role="group" aria-label="Image upload panel highlighting and exports">
          <span className="font-medium">Highlight panel:</span>
          {([["source", "sanitized source"], ["processed", "processed pixels"], ["metadata", "metadata and stats"]] as const).map(([panel, label]) => (
            <button
              key={panel}
              type="button"
              aria-pressed={activePanel === panel}
              onClick={() => setActivePanel((current) => (current === panel ? null : panel))}
              className={`rounded-md border border-border px-2 py-1 font-medium hover:bg-secondary ${activePanel === panel ? "bg-secondary text-foreground" : ""}`}
            >
              {label}
            </button>
          ))}
        </div>
      )}

      {loaded && processed && sourceStats && (
        <div className="mt-4 grid gap-5 lg:grid-cols-2">
          <div style={activePanel !== null && activePanel !== "source" ? { opacity: 0.15 } : undefined}>
            <h3 className="text-sm font-semibold">Sanitized source preview · decoded pixels re-encoded as PNG</h3>
            <figure className="mt-2">
              {/* Object-URL preview of locally re-encoded pixels; next/image cannot optimize blob URLs and the original file must never be the source. */}
              {/* eslint-disable-next-line @next/next/no-img-element -- sanitized object URL preview, see above */}
              <img
                src={loaded.sanitizedUrl}
                alt="Sanitized preview re-encoded from decoded image pixels"
                className="h-auto max-h-[320px] w-auto max-w-full rounded-lg border border-border bg-white object-contain"
              />
              <figcaption className="mt-2 max-w-[520px] text-xs leading-5 text-muted-foreground">
                {loaded.kind === "upload" ? "Uploaded image" : "Built-in synthetic sample"} · {loaded.format} · decoded {loaded.width}×{loaded.height} ·
                original bytes {loaded.byteLength.toLocaleString()} · sanitized PNG preview {loaded.sanitizedBytes.toLocaleString()} bytes.
                The original file object is never used as the preview source.
              </figcaption>
            </figure>
            {processed && (
              <label className="mt-3 block max-w-[520px] text-xs">
                <span className="flex justify-between gap-3 text-muted-foreground"><span>Inspect processed pixel</span><output className="font-mono">({inspectedX}, {inspectedY})</output></span>
                <input
                  aria-label="Inspected processed pixel"
                  type="range"
                  min={0}
                  max={processed.pixels.length - 1}
                  step={1}
                  value={clampedPixel}
                  onChange={(event) => setInspectedPixel(Number(event.target.value))}
                  className="mt-2 w-full accent-blue-600"
                />
                <span className="mt-1 block font-mono text-muted-foreground">
                  grayscale {Math.round(processed.image.pixels[clampedPixel] ?? 0)} → normalized {processed.pixels[clampedPixel]?.toFixed(4) ?? "n/a"}
                </span>
              </label>
            )}
          </div>

          <div style={activePanel !== null && activePanel !== "processed" ? { opacity: 0.15 } : undefined}>
            <h3 className="text-sm font-semibold">Processed pixels · {processed.shape[1]}×{processed.shape[0]}×1 {processed.dtype}</h3>
            <figure className="mt-2">
              <svg
                ref={svgRef}
                viewBox={`0 0 ${processed.image.width * SVG_CELL} ${processed.image.height * SVG_CELL}`}
                width={processed.image.width * SVG_CELL}
                height={processed.image.height * SVG_CELL}
                role="img"
                aria-label={`Processed grayscale pixel grid ${processed.image.width} by ${processed.image.height}; outlined cell is pixel ${inspectedX}, ${inspectedY}`}
                className="max-w-full rounded-lg border border-border bg-background"
              >
                <title>Preprocessed uploaded image pixels</title>
                {processed.image.pixels.map((value, index) => {
                  const shade = Math.max(0, Math.min(255, Math.round(255 - value)));
                  return (
                    <rect
                      key={index}
                      x={(index % processed.image.width) * SVG_CELL}
                      y={Math.floor(index / processed.image.width) * SVG_CELL}
                      width={SVG_CELL - 1}
                      height={SVG_CELL - 1}
                      fill={`rgb(${shade},${shade},${shade})`}
                    />
                  );
                })}
                <rect
                  x={inspectedX * SVG_CELL - 1}
                  y={inspectedY * SVG_CELL - 1}
                  width={SVG_CELL + 1}
                  height={SVG_CELL + 1}
                  fill="none"
                  stroke="var(--foreground)"
                  strokeWidth="1.5"
                />
              </svg>
              <figcaption className="mt-1 text-xs leading-5 text-muted-foreground">
                Pipeline: {processed.pipeline.join(" → ")}. Brightness shows the resized grayscale image; numeric normalized values are in stats and exports.
              </figcaption>
            </figure>
            <div className="mt-3 flex flex-wrap gap-2">
              <button type="button" onClick={exportSvg} className="rounded border border-border px-2 py-1 text-xs hover:bg-secondary">Export processed SVG</button>
              <button type="button" onClick={exportPython} className="rounded border border-border px-2 py-1 text-xs hover:bg-secondary">Export Python</button>
            </div>
          </div>

          <div className="lg:col-span-2" style={activePanel !== null && activePanel !== "metadata" ? { opacity: 0.15 } : undefined}>
            <h3 className="text-sm font-semibold">Metadata handling and measured preprocessing statistics</h3>
            <div className="mt-2 grid gap-4 md:grid-cols-3">
              <dl className="grid gap-2 text-xs">
                <div className="rounded-md border border-border p-2"><dt className="text-muted-foreground">Signature format</dt><dd className="font-mono">{loaded.format}</dd></div>
                <div className="rounded-md border border-border p-2"><dt className="text-muted-foreground">Decoded shape</dt><dd className="font-mono">{loaded.width}×{loaded.height} RGBA → grayscale</dd></div>
                <div className="rounded-md border border-border p-2"><dt className="text-muted-foreground">Processed shape / dtype</dt><dd className="font-mono">{processed.shape.join("×")} / {processed.dtype}</dd></div>
                <div className="rounded-md border border-border p-2"><dt className="text-muted-foreground">SHA-256 (original bytes, local only)</dt><dd className="break-all font-mono">{loaded.sha256 ?? "unavailable"}</dd></div>
              </dl>
              <div className="rounded-md border border-border p-3 text-xs leading-5 text-muted-foreground">
                <h4 className="font-semibold text-foreground">Embedded metadata markers</h4>
                {loaded.metadataMarkers.length > 0 ? (
                  <>
                    <ul className="mt-2 list-disc pl-5">
                      {loaded.metadataMarkers.map((marker) => <li key={marker}>{marker}</li>)}
                    </ul>
                    <p className="mt-2">Marker types were detected by bounded header/chunk inspection. Values were not read, displayed, stored, exported, or sent anywhere; the preview was re-encoded from decoded pixels.</p>
                  </>
                ) : (
                  <p className="mt-2">No EXIF, XMP, ICC, or text metadata marker was detected by the bounded header scan. The preview is still a fresh PNG encoded from decoded pixels.</p>
                )}
                <p className="mt-2">EXIF orientation is applied during decode so the preview matches display orientation; orientation and all other source metadata are discarded with the original bytes.</p>
              </div>
              <dl className="grid gap-2 text-xs">
                <div className="rounded-md border border-border p-2"><dt className="text-muted-foreground">Source grayscale</dt><dd className="font-mono">min {sourceStats.min.toFixed(1)} · max {sourceStats.max.toFixed(1)} · mean {sourceStats.mean.toFixed(2)}</dd></div>
                <div className="rounded-md border border-border p-2"><dt className="text-muted-foreground">Resized grayscale</dt><dd className="font-mono">min {processed.resizedStats.min.toFixed(1)} · max {processed.resizedStats.max.toFixed(1)} · mean {processed.resizedStats.mean.toFixed(2)}</dd></div>
                <div className="rounded-md border border-border p-2"><dt className="text-muted-foreground">Normalized output</dt><dd className="font-mono">min {processed.outputStats.min.toFixed(4)} · max {processed.outputStats.max.toFixed(4)} · mean {processed.outputStats.mean.toFixed(4)} · sd {processed.outputStats.standardDeviation.toFixed(4)}</dd></div>
                <div className="rounded-md border border-border p-2"><dt className="text-muted-foreground">Supported MIME types</dt><dd className="font-mono">{SUPPORTED_UPLOAD_MIME_TYPES.join(", ")}</dd></div>
              </dl>
            </div>
            <p className="mt-2 text-xs leading-5 text-muted-foreground">
              Scope: preprocessing demonstration only. Leaving or removing the image discards this section&apos;s in-memory pixels and revokes the preview URL;
              no upload, inference, face recognition, sensitive-attribute inference, OCR, or location extraction is claimed.
            </p>
          </div>
        </div>
      )}

      <p className="mt-4 text-xs leading-5 text-muted-foreground">
        Content v1.1.0 · reviewed 16 Dec 2026 (VIS-01 pass on the image preprocessing subsection: KaTeX luma/min-max formulas,
        output-mean prediction graded against measured pixels, step strip, expandable validation-and-re-encoding derivation,
        panel highlighting with dimming, processed-grid SVG and Python exports; constrained local upload with EXIF-marker
        detection and canvas re-encode metadata stripping) · Next below:
        <a className="underline underline-offset-2" href="#cnn-title"> learned CNN</a>.
      </p>
    </section>
  );
}
