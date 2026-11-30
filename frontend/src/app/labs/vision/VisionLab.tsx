"use client";

import { useEffect, useMemo, useState } from "react";
import {
  compareMasks,
  convolveValid,
  detectComponents,
  makeSyntheticGroundTruth,
  makeSyntheticImage,
  maxPoolValid,
  relu,
  thresholdMask,
} from "@/lib/vision/image-ops";

type KernelName = "edge-x" | "edge-y" | "blur" | "identity";
const KERNELS: Record<KernelName, { title: string; values: number[][] }> = {
  "edge-x": { title: "Sobel x", values: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]] },
  "edge-y": { title: "Sobel y", values: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]] },
  blur: { title: "Box blur", values: [[1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9]] },
  identity: { title: "Identity center", values: [[0, 0, 0], [0, 1, 0], [0, 0, 0]] },
};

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
}: {
  title: string;
  width: number;
  height: number;
  values: number[];
  kind: "signed" | "activation" | "mask";
  selectedIndex?: number;
  onSelect?: (index: number) => void;
}) {
  const maxAbs = Math.max(0, ...values.map((value) => Math.abs(value)));
  return (
    <section className="map-panel" aria-label={title}>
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
  const [kernelName, setKernelName] = useState<KernelName>("edge-x");
  const [stride, setStride] = useState(1);
  const [threshold, setThreshold] = useState(128);
  const [selectedIndex, setSelectedIndex] = useState(22);
  const [playing, setPlaying] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);

  const kernel = KERNELS[kernelName];
  const rawFeature = useMemo(() => convolveValid(image, kernel.values, { stride }), [image, kernel.values, stride]);
  const activated = useMemo(() => relu(rawFeature), [rawFeature]);
  const pooled = useMemo(() => maxPoolValid(activated, 2, 2), [activated]);
  const mask = useMemo(() => thresholdMask(image, threshold), [image, threshold]);
  const metrics = useMemo(() => compareMasks(mask, truth), [mask, truth]);
  const components = useMemo(() => detectComponents(mask), [mask]);
  const activeCell = Math.min(selectedIndex, rawFeature.pixels.length - 1);
  const outputX = activeCell % rawFeature.width;
  const outputY = Math.floor(activeCell / rawFeature.width);
  const sourceX = outputX * stride;
  const sourceY = outputY * stride;
  const sourcePatch = Array.from({ length: 3 }, (_, row) => Array.from({ length: 3 }, (_, column) => image.pixels[(sourceY + row) * image.width + sourceX + column]));
  const activeComponent = components[0];

  useEffect(() => {
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setReducedMotion(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  useEffect(() => {
    if (!playing || reducedMotion) return;
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") {
        setSelectedIndex((current) => (current + 1) % rawFeature.pixels.length);
      }
    }, 420);
    return () => window.clearInterval(timer);
  }, [playing, reducedMotion, rawFeature.pixels.length]);

  useEffect(() => {
    setSelectedIndex((index) => Math.min(index, rawFeature.pixels.length - 1));
  }, [rawFeature.pixels.length]);

  const togglePlayback = () => {
    if (reducedMotion) {
      setSelectedIndex((index) => (index + 1) % rawFeature.pixels.length);
      return;
    }
    setPlaying((value) => !value);
  };

  const displayedBoxes = components.length
    ? components.map((box, index) => `#${index + 1}: x=[${box.xMin}, ${box.xMaxExclusive}), y=[${box.yMin}, ${box.yMaxExclusive}), area ${box.area} px`).join(" · ")
    : "No foreground components at this threshold.";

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
      <div className="provenance"><strong>Data source:</strong> generated in code as a 9×9 grayscale image. Background = 12, dim 5×5 halo = 96, bright 3×3 object = 210; ground truth marks only the bright 3×3 region. No upload, camera, external asset, model, or network request is used.</div>

      <section className="card" aria-labelledby="convolution-title">
        <h2 id="convolution-title">1. Convolution and pooling</h2>
        <div className="controls">
          <label>Kernel
            <select value={kernelName} onChange={(event) => { setKernelName(event.target.value as KernelName); setPlaying(false); }}>
              {Object.entries(KERNELS).map(([key, value]) => <option key={key} value={key}>{value.title}</option>)}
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
            <p className="small math">output[{outputY}, {outputX}] = Σᵢⱼ image[{sourceY}+i, {sourceX}+j] · kernel[i,j]</p>
          </section>
          <ScalarGrid title={`Convolution response · ${rawFeature.width}×${rawFeature.height}`} width={rawFeature.width} height={rawFeature.height} values={rawFeature.pixels} kind="signed" selectedIndex={activeCell} onSelect={(index) => { setSelectedIndex(index); setPlaying(false); }} />
          <ScalarGrid title="ReLU feature map" width={activated.width} height={activated.height} values={activated.pixels} kind="activation" />
          <ScalarGrid title={`2×2 max pool · ${pooled.width}×${pooled.height}`} width={pooled.width} height={pooled.height} values={pooled.pixels} kind="activation" />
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
        <p className="callout math">IoU = TP / (TP + FP + FN) = {metrics.iou === null ? "undefined for an empty union" : metrics.iou.toFixed(3)}. Dice = 2TP / (2TP + FP + FN) = {metrics.dice === null ? "undefined for empty masks" : metrics.dice.toFixed(3)}. Pixel accuracy can hide errors when background dominates, so inspect overlap and counts too.</p>
        <p className="bbox"><strong>4-connected component boxes:</strong> {displayedBoxes}</p>
        {activeComponent && <p className="small">Largest component’s half-open bounds are x=[{activeComponent.xMin}, {activeComponent.xMaxExclusive}), y=[{activeComponent.yMin}, {activeComponent.yMaxExclusive}). Bounds use pixel-edge coordinates; area is the exact number of foreground pixels.</p>}
      </section>

      <section className="card" aria-labelledby="limitations-title" style={{ marginTop: "1rem" }}>
        <h2 id="limitations-title">What this slice demonstrates</h2>
        <p>All feature maps, masks, metric counts and boxes are recomputed from the displayed fixture and current controls. The synthetic labels make exact metric checks possible; they do not measure generalization.</p>
        <ul>
          <li>2D correlation is used: the kernel is applied as written, without flipping. Some libraries call this convolution; the convention is shown explicitly.</li>
          <li>Only grayscale valid-padding convolution, stride, dilation, ReLU, non-overlapping max pooling, binary thresholding and 4-connected components are implemented here.</li>
          <li>No learned CNN, class probabilities, Grad-CAM, object confidence score, pretrained model or real-world image support is implied.</li>
          <li>Color heatmaps have exact values and accessible text labels; selecting a response links it to the source patch. The textual tables remain available when color or motion is unavailable.</li>
        </ul>
      </section>
    </main>
  );
}
