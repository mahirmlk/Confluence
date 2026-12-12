import { CLASS_COLOR_HEX, regressionColormap } from "../../visualization/src/colors.ts";
import type { GuestRunSnapshot } from "./guest-runs.ts";

const WIDTH = 900;
const HEIGHT = 640;
const PLOT = { left: 82, top: 74, width: 778, height: 432 };
const INK = "#172033";
const GRID_STROKE = "#ffffff";

function xml(value: unknown): string {
  return String(value).replace(/[&<>"']/gu, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&apos;" })[character]!);
}

function number(value: number): string {
  return Number.isFinite(value) ? Number(value.toPrecision(5)).toString() : "not available";
}

function classColor(label: number): string {
  return CLASS_COLOR_HEX[((Math.trunc(label) % CLASS_COLOR_HEX.length) + CLASS_COLOR_HEX.length) % CLASS_COLOR_HEX.length];
}

function colorRamp(value: number, min: number, max: number): string {
  const normalized = max > min ? (value - min) / (max - min) : 0.5;
  const [red, green, blue] = regressionColormap(normalized);
  return `rgb(${red},${green},${blue})`;
}

function axisLabel(run: GuestRunSnapshot, dimension: 0 | 1): string {
  const metadata = "viz_metadata" in run.result ? run.result.viz_metadata : null;
  if (metadata?.pca_applied && metadata.explained_variance_ratio?.[dimension] !== undefined) {
    return `PC${dimension + 1} (${(metadata.explained_variance_ratio[dimension] * 100).toFixed(1)}%)`;
  }
  const feature = metadata && "feature_names" in metadata ? metadata.feature_names?.[dimension] : undefined;
  if (feature && metadata) return `${feature}${metadata.scaled ? " · scaled" : ""}`;
  return metadata?.scaled ? `Scaled Feature ${dimension + 1}` : `Feature ${dimension + 1}`;
}

function plotTicks(min: number, max: number, horizontal: boolean): string {
  return [0, 1, 2, 3, 4].map((tick) => {
    const ratio = tick / 4;
    const x = horizontal ? PLOT.left + ratio * PLOT.width : PLOT.left - 8;
    const y = horizontal ? PLOT.top + PLOT.height + 6 : PLOT.top + (1 - ratio) * PLOT.height + 4;
    const value = min + ratio * (max - min);
    return horizontal
      ? `<line x1="${x}" y1="${PLOT.top}" x2="${x}" y2="${PLOT.top + PLOT.height}" stroke="#cbd5e1" stroke-dasharray="2 5"/><text x="${x}" y="${y + 18}" text-anchor="middle">${xml(number(value))}</text>`
      : `<line x1="${PLOT.left}" y1="${y - 4}" x2="${PLOT.left + PLOT.width}" y2="${y - 4}" stroke="#cbd5e1" stroke-dasharray="2 5"/><text x="${x}" y="${y}" text-anchor="end">${xml(number(value))}</text>`;
  }).join("");
}

function classLegend(labels: number[], names: string[], y: number, title = "Observed / fitted labels", fallbackPrefix = "Class"): string {
  const uniqueLabels = [...new Set(labels)].sort((left, right) => left - right);
  if (!uniqueLabels.length) return "";
  const items = uniqueLabels.map((label, index) => {
    const x = PLOT.left + (index % 5) * 152;
    const itemY = y + Math.floor(index / 5) * 20;
    const name = label === -1 && fallbackPrefix === "Cluster" ? "Noise" : names[label] ?? `${fallbackPrefix} ${label}`;
    return `<g><title>${xml(name)}</title><circle cx="${x}" cy="${itemY - 4}" r="5" fill="${label < 0 ? "#6b7280" : classColor(label)}" stroke="#ffffff"/><text x="${x + 10}" y="${itemY}" font-size="11">${xml(name.length > 20 ? `${name.slice(0, 19)}…` : name)}</text></g>`;
  }).join("");
  return `<g font-family="system-ui,sans-serif" fill="${INK}"><text x="${PLOT.left}" y="${y - 16}" font-size="11" font-weight="700">${xml(title)}</text>${items}</g>`;
}

function continuousLegend(title: string, min: number, max: number, y: number): string {
  return `<g font-family="system-ui,sans-serif" fill="${INK}"><text x="${PLOT.left}" y="${y - 16}" font-size="11" font-weight="700">${xml(title)}</text><defs><linearGradient id="surface-scale" x1="0" x2="1"><stop offset="0%" stop-color="${colorRamp(min, min, max)}"/><stop offset="100%" stop-color="${colorRamp(max, min, max)}"/></linearGradient></defs><rect x="${PLOT.left}" y="${y - 8}" width="200" height="10" fill="url(#surface-scale)"/><text x="${PLOT.left}" y="${y + 16}" font-size="10">${xml(number(min))}</text><text x="${PLOT.left + 200}" y="${y + 16}" text-anchor="end" font-size="10">${xml(number(max))}</text></g>`;
}

function axes(xMin: number, xMax: number, yMin: number, yMax: number, xTitle: string, yTitle: string): string {
  return `<g font-family="ui-monospace,monospace" font-size="10" fill="${INK}" stroke="none">${plotTicks(xMin, xMax, true)}${plotTicks(yMin, yMax, false)}<text x="${PLOT.left + PLOT.width / 2}" y="${HEIGHT - 40}" text-anchor="middle" font-size="12">${xml(xTitle)}</text><text x="20" y="${PLOT.top + PLOT.height / 2}" text-anchor="middle" font-size="12" transform="rotate(-90 20 ${PLOT.top + PLOT.height / 2})">${xml(yTitle)}</text></g><rect x="${PLOT.left}" y="${PLOT.top}" width="${PLOT.width}" height="${PLOT.height}" fill="none" stroke="#64748b"/>`;
}

function svgShell(run: GuestRunSnapshot, title: string, description: string, plot: string, axis: string, legend: string): string {
  const mode = run.result.cache_hit ? "saved run reused a cached deterministic result" : "recorded local computation";
  const metadata = `${run.title} · ${run.config.algorithm} · ${run.config.dataset_name} · seed ${run.config.seed} · ${mode} · run ${run.id}`;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${WIDTH}" height="${HEIGHT}" viewBox="0 0 ${WIDTH} ${HEIGHT}" role="img" aria-labelledby="title description"><title id="title">${xml(title)}</title><desc id="description">${xml(description)}. ${xml(metadata)}.</desc><rect width="100%" height="100%" fill="#ffffff"/><g font-family="system-ui,sans-serif" fill="${INK}"><text x="${PLOT.left}" y="32" font-size="20" font-weight="700">${xml(title)}</text><text x="${PLOT.left}" y="53" font-size="11" fill="#475569">${xml(metadata)}</text></g>${plot}${axis}${legend}</svg>`;
}

export function guestRunSvg(run: GuestRunSnapshot): string {
  const result = run.result;
  if ("embedding" in result) {
    const embedding = result.embedding;
    if (embedding.length === 0) throw new Error("This saved run has no embedding coordinates to export.");
    const xValues = embedding.map((point) => point[0]);
    const yValues = embedding.map((point) => point[1]);
    const minX = Math.min(...xValues), maxX = Math.max(...xValues), minY = Math.min(...yValues), maxY = Math.max(...yValues);
    const xPad = Math.max((maxX - minX) * 0.04, 1e-6), yPad = Math.max((maxY - minY) * 0.04, 1e-6);
    const xMin = minX - xPad, xMax = maxX + xPad, yMin = minY - yPad, yMax = maxY + yPad;
    const labels = result.points.y;
    const names = "class_names" in run.config ? run.config.class_names : [];
    const dots = embedding.map((point, index) => {
      const x = PLOT.left + ((point[0] - xMin) / (xMax - xMin)) * PLOT.width;
      const y = PLOT.top + PLOT.height - ((point[1] - yMin) / (yMax - yMin)) * PLOT.height;
      const label = labels[index] ?? 0;
      return `<circle cx="${x}" cy="${y}" r="4" fill="${classColor(label)}" fill-opacity="0.82" stroke="#ffffff" stroke-width="1"><title>Sample ${index + 1} · ${xml(names[label] ?? `Label ${label}`)} · (${xml(number(point[0]))}, ${xml(number(point[1]))})</title></circle>`;
    }).join("");
    return svgShell(run, `${run.config.algorithm.toUpperCase()} embedding`, `Two-dimensional ${run.config.algorithm} embedding of ${embedding.length} saved samples. Distances and axes retain the reducer-specific interpretation.`, dots, axes(xMin, xMax, yMin, yMax, "Embedding dimension 1", "Embedding dimension 2"), classLegend(labels, names, 558, "Input label IDs", "Label"));
  }

  const grid = "label_grid" in result ? result.label_grid : result.grid;
  if (!grid.length || !grid[0]?.length) throw new Error("This saved run has no visualization grid to export.");
  const isClustering = "label_grid" in result;
  const bounds = result.grid_bounds;
  const rows = grid.length, columns = grid[0].length;
  const cellWidth = PLOT.width / columns, cellHeight = PLOT.height / rows;
  const values = grid.flat();
  const maxClusterLabel = isClustering ? Math.max(-1, ...result.metrics.sample_cluster_labels.filter((label) => label >= 0)) : -1;
  const classNames = isClustering
    ? Array.from({ length: maxClusterLabel + 1 }, (_, index) => `Cluster ${index}`)
    : run.config.family === "classification" && run.config.dataset_name === "uploaded-csv"
      ? run.config.class_names
      : result.viz_metadata?.class_names ?? [];
  const isMulticlass = run.config.family === "classification" && classNames.length > 2;
  const categorical = isClustering || isMulticlass;
  const scaleMin = run.config.family === "regression" ? Math.min(...values, ...result.points.y) : 0;
  const scaleMax = run.config.family === "regression" ? Math.max(...values, ...result.points.y) : 1;
  const cells = grid.map((row, rowIndex) => row.map((value, columnIndex) => {
    const color = categorical ? (isClustering && value < 0 ? "#6b7280" : classColor(value)) : colorRamp(value, scaleMin, scaleMax);
    const x = PLOT.left + columnIndex * cellWidth;
    const y = PLOT.top + (rows - rowIndex - 1) * cellHeight;
    const valueLabel = isClustering && value === -1 ? "noise" : `${isClustering ? "cluster" : categorical ? "class" : run.config.family === "regression" ? "predicted target" : "class-1 probability"} ${number(value)}`;
    return `<rect x="${x}" y="${y}" width="${cellWidth + 0.25}" height="${cellHeight + 0.25}" fill="${color}" stroke="${GRID_STROKE}" stroke-width="0.12"><title>Grid row ${rowIndex + 1}, column ${columnIndex + 1} · ${xml(valueLabel)}</title></rect>`;
  }).join("")).join("");

  const pointLabels = "label_grid" in result ? result.metrics.sample_cluster_labels : result.points.y;
  const points = result.points.X.map((point, index) => {
    const x = PLOT.left + ((point[0] - bounds.x_min) / (bounds.x_max - bounds.x_min)) * PLOT.width;
    const y = PLOT.top + PLOT.height - ((point[1] - bounds.y_min) / (bounds.y_max - bounds.y_min)) * PLOT.height;
    const label = pointLabels[index] ?? 0;
    const fill = run.config.family === "regression"
      ? colorRamp(result.points.y[index], scaleMin, scaleMax)
      : isClustering && label < 0 ? "#6b7280" : classColor(label);
    const sampleId = run.source_data?.row_ids[index] ?? `Sample ${index + 1}`;
    return `<circle cx="${x}" cy="${y}" r="3.5" fill="${fill}" fill-opacity="0.9" stroke="#ffffff" stroke-width="1"><title>${xml(sampleId)} · ${run.config.family === "regression" ? `observed target ${xml(number(result.points.y[index]))}` : `${xml(isClustering ? "fitted cluster" : "input class")} ${xml(isClustering && label === -1 ? "noise" : classNames[label] ?? label)}`} · (${xml(number(point[0]))}, ${xml(number(point[1]))})</title></circle>`;
  }).join("");

  const contour = !isClustering && "contour_lines" in result ? result.contour_lines.map((line) => {
    if (line.length < 2) return "";
    const d = line.map((point, index) => `${index ? "L" : "M"} ${PLOT.left + (point[1] / Math.max(1, columns - 1)) * PLOT.width} ${PLOT.top + ((rows - 1 - point[0]) / Math.max(1, rows - 1)) * PLOT.height}`).join(" ");
    return `<path d="${d}" fill="none" stroke="#0f172a" stroke-opacity="0.75" stroke-width="1.5"/>`;
  }).join("") : "";
  const plot = `<g shape-rendering="crispEdges">${cells}</g><g>${contour}${points}</g>`;
  const axis = axes(bounds.x_min, bounds.x_max, bounds.y_min, bounds.y_max, axisLabel(run, 0), axisLabel(run, 1));
  const legend = run.config.family === "regression"
    ? continuousLegend("Predicted and observed target value", scaleMin, scaleMax, 558)
    : categorical
      ? classLegend(pointLabels, classNames, 558, isClustering ? "Fitted cluster assignments" : "Input class labels", isClustering ? "Cluster" : "Class")
      : continuousLegend(`Class-1 probability · class ${classNames[1] ?? "1"} is positive`, 0, 1, 558);
  const title = run.config.family === "regression" ? "Saved regression surface" : isClustering ? "Saved cluster assignment surface" : isMulticlass ? "Saved predicted class surface" : "Saved class probability surface";
  const description = run.config.family === "regression"
    ? `Measured ${rows} by ${columns} regression prediction grid and ${result.points.X.length} observed samples. Color maps to the saved predicted and observed target values.`
    : isClustering
      ? `Measured ${rows} by ${columns} ${run.config.algorithm} assignment grid (${result.metrics.grid_assignment}) with ${result.points.X.length} samples colored by their fitted cluster assignments${run.config.algorithm === "dbscan" ? "; noise points are labeled separately" : ""}.`
      : `Measured ${rows} by ${columns} classifier output grid with ${result.points.X.length} plotted input samples. ${isMulticlass ? "Grid color is the encoded predicted class; it is not a class probability." : "Grid color is the saved positive-class probability."}`;
  return svgShell(run, title, description, plot, axis, legend);
}
