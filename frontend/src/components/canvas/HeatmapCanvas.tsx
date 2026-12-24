"use client";

import React, { useRef, useEffect, useCallback, forwardRef } from "react";
import { getLabTheme, isDarkMode, labClassInk, labFieldRgb, labProbabilityRgb, labShapeForClass, traceLabMarker } from "@confluence/visualization/lab-theme";
import { sanitizeGrid, resolvePlotBounds, hasDrawableGrid } from "./plot-model";
export { regressionColormap } from "@confluence/visualization/colors";

interface VizMetadata {
  original_features: number;
  displayed_dimensions: number;
  scaled: boolean;
  pca_applied: boolean;
  explained_variance_ratio: number[] | null;
  total_variance_explained: number | null;
  feature_names?: string[];
  class_names?: string[];
}

interface GridCell {
  row: number;
  column: number;
}

interface CanvasPointEvent {
  currentTarget: HTMLCanvasElement;
  clientX: number;
  clientY: number;
}

interface HeatmapCanvasProps {
  grid: number[][];
  contourLines?: number[][][];
  points?: { X: number[][]; y: number[] };
  gridBounds?: { x_min: number; x_max: number; y_min: number; y_max: number };
  width: number;
  height: number;
  colormap?: (value: number) => [number, number, number];
  vizMetadata?: VizMetadata | null;
  ariaLabel?: string;
  /** Enable bounded numeric cell inspection on primary-sized views only. */
  inspectable?: boolean;
  /** Draw the in-canvas legend. The ML lab renders an HTML legend above the
   * chart instead (ML_LAB_DESIGN §5); other labs keep the canvas legend. */
  showCanvasLegend?: boolean;
  /** Row index (into points) shown with a stable selection halo. */
  selectedPointIndex?: number | null;
  /** Row indices ringed as mistakes by the point inspector. */
  highlightPointIndices?: readonly number[];
  /** Called with a point row index when the visitor clicks/taps a plotted
   * point. Grid-cell inspection still applies away from points. */
  onPointSelect?: (index: number) => void;
  /** Remove surface fills and strengthen the contour (design §5). */
  highContrast?: boolean;
  /** Wheel zoom, drag pan and +/-/0 keys for dense plots (design §5). */
  zoomable?: boolean;
}

interface ViewWindow { x0: number; x1: number; y0: number; y1: number; }

/**
 * Lab default surface: integer grids use the predicted class's soft field;
 * continuous probability grids blend the two binary fields. A value is
 * treated as a class index only when it is (near-)integral, which is how the
 * local worker encodes multiclass surfaces; probabilities stay continuous.
 */
const labDefaultColormap = (value: number, dark: boolean): [number, number, number] => {
  const rounded = Math.round(value);
  if (Math.abs(value - rounded) < 0.01 && rounded >= 0) {
    return labFieldRgb(rounded, dark);
  }
  return labProbabilityRgb(value, dark);
};

function formatAxisTick(value: number): string {
  return Number.parseFloat(value.toPrecision(3)).toString();
}

function gridToImageData(grid: number[][], colormap: (v: number) => [number, number, number]): ImageData {
  const rows = grid.length;
  const cols = grid[0]?.length ?? 0;
  if (rows === 0 || cols === 0) return new ImageData(1, 1);
  const imageData = new ImageData(cols, rows);
  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      const [r, g, b] = colormap(grid[rows - 1 - y][x]);
      const idx = (y * cols + x) * 4;
      imageData.data[idx] = r;
      imageData.data[idx + 1] = g;
      imageData.data[idx + 2] = b;
      imageData.data[idx + 3] = 200;
    }
  }
  return imageData;
}

// Padding for axis labels
const PAD_LEFT = 60;
const PAD_BOTTOM = 40;
const PAD_TOP = 10;
const PAD_RIGHT = 10;

export const HeatmapCanvas = forwardRef<HTMLCanvasElement, HeatmapCanvasProps>(function HeatmapCanvas(
  {
    grid: gridInput,
    contourLines = [],
    points,
    gridBounds,
    width,
    height,
    colormap,
    vizMetadata,
    ariaLabel,
    inspectable = false,
    showCanvasLegend = true,
    selectedPointIndex = null,
    highlightPointIndices,
    onPointSelect,
    highContrast = false,
    zoomable = false,
  },
  ref
) {
  const dark = isDarkMode();
  const theme = getLabTheme(dark);
  const activeColormap = React.useMemo(
    () => colormap ?? (highContrast
      ? () => (dark ? [36, 38, 37] as [number, number, number] : [255, 254, 251] as [number, number, number])
      : (value: number) => labDefaultColormap(value, dark)),
    [colormap, dark, highContrast],
  );
  const internalRef = useRef<HTMLCanvasElement>(null);
  const inspectorId = React.useId();
  const selectedCellDescriptionId = `${inspectorId}-selected-cell-description`;
  const canvasRef = (ref as React.RefObject<HTMLCanvasElement>) || internalRef;
  const prevGridRef = useRef<number[][] | null>(null);
  const animRef = useRef<number | null>(null);
  const [selectedCell, setSelectedCell] = React.useState<GridCell>({ row: 0, column: 0 });
  const [hoveredCell, setHoveredCell] = React.useState<GridCell | null>(null);
  const [announcedDescription, setAnnouncedDescription] = React.useState("");

  const plotW = width - PAD_LEFT - PAD_RIGHT;
  const plotH = height - PAD_TOP - PAD_BOTTOM;
  // Tolerate empty/ragged grids from any local run: sanitize once so every
  // painter and hit test below shares one drawable matrix (possibly empty,
  // in which case points still render on their own bounds).
  const grid = React.useMemo(() => sanitizeGrid(gridInput) ?? [], [gridInput]);
  const gridRows = grid.length;
  const gridColumns = grid[0]?.length ?? 0;
  const baseBounds = React.useMemo(
    () => resolvePlotBounds(gridBounds, points?.X),
    [gridBounds, points],
  );

  // Pan/zoom view window (dense plots): null = full fitted domain. A new
  // fit (gridBounds change) resets it so stale domains never carry over.
  const [viewWindow, setViewWindow] = React.useState<ViewWindow | null>(null);
  const lastBoundsRef = React.useRef<string>("");
  React.useEffect(() => {
    const key = baseBounds ? `${baseBounds.x_min}|${baseBounds.x_max}|${baseBounds.y_min}|${baseBounds.y_max}` : "";
    if (key !== lastBoundsRef.current) {
      lastBoundsRef.current = key;
      setViewWindow(null);
    }
  }, [baseBounds]);
  const effBounds = React.useMemo(
    () => (viewWindow && baseBounds
      ? { x_min: viewWindow.x0, x_max: viewWindow.x1, y_min: viewWindow.y0, y_max: viewWindow.y1 }
      : baseBounds),
    [viewWindow, baseBounds],
  );
  const clampViewWindow = React.useCallback((next: ViewWindow): ViewWindow | null => {
    if (!baseBounds) return null;
    const fullX = baseBounds.x_max - baseBounds.x_min;
    const fullY = baseBounds.y_max - baseBounds.y_min;
    if (!(fullX > 0) || !(fullY > 0)) return null;
    const spanX = Math.min(fullX, Math.max(fullX / 60, next.x1 - next.x0));
    const spanY = Math.min(fullY, Math.max(fullY / 60, next.y1 - next.y0));
    const centerX = (next.x0 + next.x1) / 2;
    const centerY = (next.y0 + next.y1) / 2;
    const halfX = spanX / 2;
    const halfY = spanY / 2;
    const clampedCenterX = Math.min(baseBounds.x_max - halfX, Math.max(baseBounds.x_min + halfX, centerX));
    const clampedCenterY = Math.min(baseBounds.y_max - halfY, Math.max(baseBounds.y_min + halfY, centerY));
    if (spanX >= fullX && spanY >= fullY) return null;
    return { x0: clampedCenterX - halfX, x1: clampedCenterX + halfX, y0: clampedCenterY - halfY, y1: clampedCenterY + halfY };
  }, [baseBounds]);

  // Uniform (aspect-preserving) letterbox inside the padded plot area so
  // distances stay truthful in data units (design §5). Every painter and
  // hit test below shares this one transform; axes state the ranges.
  const dataXRange = effBounds && effBounds.x_max > effBounds.x_min ? effBounds.x_max - effBounds.x_min : null;
  const dataYRange = effBounds && effBounds.y_max > effBounds.y_min ? effBounds.y_max - effBounds.y_min : null;
  const fitScale = dataXRange && dataYRange && plotW > 0 && plotH > 0
    ? Math.min(plotW / dataXRange, plotH / dataYRange)
    : 1;
  const destW = dataXRange ? dataXRange * fitScale : Math.max(0, plotW);
  const destH = dataYRange ? dataYRange * fitScale : Math.max(0, plotH);
  const destX = PAD_LEFT + Math.max(0, (plotW - destW) / 2);
  const destY = PAD_TOP + Math.max(0, (plotH - destH) / 2);

  const clampCell = useCallback((cell: GridCell): GridCell => ({
    row: Math.max(0, Math.min(gridRows - 1, cell.row)),
    column: Math.max(0, Math.min(gridColumns - 1, cell.column)),
  }), [gridRows, gridColumns]);

  const selected = clampCell(selectedCell);
  const inspectedCell = hoveredCell ? clampCell(hoveredCell) : selected;
  const getCellDescription = useCallback((cell: GridCell): string => {
    if (gridRows === 0 || gridColumns === 0) return "No plotted grid values are available.";
    const bounded = clampCell(cell);
    const value = grid[bounded.row]?.[bounded.column];
    if (typeof value !== "number" || !Number.isFinite(value)) return `Grid row ${bounded.row + 1}, column ${bounded.column + 1}: value unavailable.`;
    const coordinates = effBounds
      ? `; x ${String(effBounds.x_min + ((bounded.column + 0.5) / gridColumns) * (effBounds.x_max - effBounds.x_min))}, y ${String(effBounds.y_min + ((bounded.row + 0.5) / gridRows) * (effBounds.y_max - effBounds.y_min))}`
      : "";
    return `Grid row ${bounded.row + 1}, column ${bounded.column + 1}${coordinates}; plotted value ${String(value)}.`;
  }, [clampCell, grid, effBounds, gridColumns, gridRows]);

  const getCellFromPointer = useCallback((event: CanvasPointEvent): GridCell | null => {
    if (gridRows === 0 || gridColumns === 0 || destW <= 0 || destH <= 0) return null;
    const rect = event.currentTarget.getBoundingClientRect();
    const canvas = event.currentTarget;
    if (canvas.clientWidth <= 0 || canvas.clientHeight <= 0) return null;
    const x = (event.clientX - rect.left - canvas.clientLeft) * (canvas.width / canvas.clientWidth);
    const y = (event.clientY - rect.top - canvas.clientTop) * (canvas.height / canvas.clientHeight);
    if (x < destX || x >= destX + destW || y < destY || y >= destY + destH) return null;
    const column = Math.min(gridColumns - 1, Math.floor(((x - destX) / destW) * gridColumns));
    const displayedRow = Math.min(gridRows - 1, Math.floor(((y - destY) / destH) * gridRows));
    // The rendered ImageData flips rows vertically; map the inspected pixel back to its source grid row.
    return { row: gridRows - 1 - displayedRow, column };
  }, [gridColumns, gridRows, destX, destY, destW, destH]);

  const drawGrid = useCallback((ctx: CanvasRenderingContext2D, g: number[][], alpha: number) => {
    if (!hasDrawableGrid(g)) return;
    const rows = g.length;
    const cols = g[0].length;
    const imageData = gridToImageData(g, activeColormap);
    const offscreen = document.createElement("canvas");
    offscreen.width = cols;
    offscreen.height = rows;
    offscreen.getContext("2d")!.putImageData(imageData, 0, 0);
    ctx.globalAlpha = alpha;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(offscreen, destX, destY, destW, destH);
    ctx.globalAlpha = 1;
  }, [destX, destY, destW, destH, activeColormap]);

  const drawAxisLabels = useCallback((ctx: CanvasRenderingContext2D) => {
    ctx.save();

    // X-axis label
    let xLabel = vizMetadata?.scaled ? "Scaled Feature 1" : "Feature 1";
    if (vizMetadata?.pca_applied && vizMetadata.explained_variance_ratio) {
      const pct = (vizMetadata.explained_variance_ratio[0] * 100).toFixed(1);
      xLabel = `PC1 (${pct}%)`;
    } else if (vizMetadata?.feature_names?.length === 2) {
      xLabel = `${vizMetadata.feature_names[0]} · scaled`;
    }
    ctx.font = "12px sans-serif";
    ctx.fillStyle = theme.muted;
    ctx.textAlign = "center";
    ctx.fillText(xLabel, PAD_LEFT + plotW / 2, height - 6, plotW);

    // Y-axis label
    let yLabel = vizMetadata?.scaled ? "Scaled Feature 2" : "Feature 2";
    if (vizMetadata?.pca_applied && vizMetadata.explained_variance_ratio) {
      const pct = (vizMetadata.explained_variance_ratio[1] * 100).toFixed(1);
      yLabel = `PC2 (${pct}%)`;
    } else if (vizMetadata?.feature_names?.length === 2) {
      yLabel = `${vizMetadata.feature_names[1]} · scaled`;
    }
    ctx.save();
    ctx.translate(14, PAD_TOP + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText(yLabel, 0, 0, plotH);
    ctx.restore();

    // Axis frame at the letterboxed data rect
    ctx.strokeStyle = theme.rule;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(destX, destY);
    ctx.lineTo(destX, destY + destH);
    ctx.lineTo(destX + destW, destY + destH);
    ctx.stroke();

    // Numeric ticks in data units (5 per axis, fitted to the letterbox).
    if (effBounds && destW > 0 && destH > 0) {
      ctx.font = "10px sans-serif";
      ctx.fillStyle = theme.muted;
      ctx.strokeStyle = theme.rule;
      for (let i = 0; i <= 4; i += 1) {
        const fraction = i / 4;
        const tickX = destX + fraction * destW;
        const valueX = effBounds.x_min + fraction * (effBounds.x_max - effBounds.x_min);
        ctx.beginPath();
        ctx.moveTo(tickX, destY + destH);
        ctx.lineTo(tickX, destY + destH + 4);
        ctx.stroke();
        ctx.textAlign = "center";
        ctx.fillText(formatAxisTick(valueX), tickX, destY + destH + 16, 64);
        const tickY = destY + destH - fraction * destH;
        const valueY = effBounds.y_min + fraction * (effBounds.y_max - effBounds.y_min);
        ctx.beginPath();
        ctx.moveTo(destX - 4, tickY);
        ctx.lineTo(destX, tickY);
        ctx.stroke();
        ctx.textAlign = "right";
        ctx.fillText(formatAxisTick(valueY), destX - 6, tickY + 3, 52);
      }
    }

    ctx.restore();
  }, [vizMetadata, plotW, plotH, height, theme, effBounds, destX, destY, destW, destH]);

  const drawLegend = useCallback((ctx: CanvasRenderingContext2D) => {
    if (!showCanvasLegend || !points) return;
    const uniqueLabels = [...new Set(points.y)].sort((a, b) => a - b);
    if (uniqueLabels.length === 0) return;

    const classNamesList = vizMetadata?.class_names ?? [];

    ctx.save();

    // Position legend inside plot area (top-right)
    const legendX = PAD_LEFT + plotW - 130;
    let legendY = PAD_TOP + 10;

    // Background
    const itemHeight = 16;
    const legendHeight = (contourLines.length > 0 ? uniqueLabels.length + 1 : uniqueLabels.length) * itemHeight + 22;
    ctx.fillStyle = theme.panel;
    ctx.globalAlpha = 0.94;
    ctx.strokeStyle = theme.rule;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(legendX - 6, legendY - 4, 124, legendHeight, 4);
    ctx.fill();
    ctx.stroke();
    ctx.globalAlpha = 1;

    // Title
    ctx.font = "bold 10px sans-serif";
    ctx.fillStyle = theme.text;
    ctx.textAlign = "left";
    ctx.fillText("Legend", legendX, legendY + 8);
    legendY += 22;

    // Class items (observed class = shape + ink)
    ctx.font = "10px sans-serif";
    uniqueLabels.forEach((label) => {
      const name = classNamesList[label] ?? `Class ${label}`;
      traceLabMarker(ctx, labShapeForClass(label), legendX + 6, legendY - 3, 4.5);
      ctx.fillStyle = labClassInk(label, dark);
      ctx.fill();
      ctx.strokeStyle = theme.plot;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = theme.text;
      ctx.fillText(name.length > 18 ? `${name.slice(0, 17)}…` : name, legendX + 16, legendY, 104);
      legendY += itemHeight;
    });

    // Decision boundary indicator
    if (contourLines.length > 0) {
      ctx.strokeStyle = theme.boundary;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(legendX, legendY - 3);
      ctx.lineTo(legendX + 12, legendY - 3);
      ctx.stroke();

      ctx.fillStyle = theme.text;
      ctx.font = "10px sans-serif";
      ctx.fillText("Boundary", legendX + 16, legendY);
    }

    ctx.restore();
  }, [showCanvasLegend, points, contourLines, plotW, vizMetadata, theme, dark]);

  const drawOverlays = useCallback((ctx: CanvasRenderingContext2D) => {
    // Clip surface features to the (possibly zoomed) data rect.
    ctx.save();
    ctx.beginPath();
    ctx.rect(destX, destY, destW, destH);
    ctx.clip();
    // Draw decision boundary contour: one restrained 2px ink line at the
    // run's threshold. Boundary distance is not certainty (design §5).
    if (contourLines.length > 0 && gridRows > 1 && gridColumns > 1) {
      const rows = gridRows;
      const cols = gridColumns;

      ctx.strokeStyle = theme.boundary;
      ctx.lineWidth = highContrast ? 3 : 2;
      ctx.lineJoin = "round";
      contourLines.forEach((contour) => {
        if (contour.length < 2) return;
        ctx.beginPath();
        contour.forEach((point, i) => {
          if (!Number.isFinite(point[0]) || !Number.isFinite(point[1])) return;
          const px = destX + (point[1] / (cols - 1)) * destW;
          const py = destY + ((rows - 1 - point[0]) / (rows - 1)) * destH;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      });
    }

    // Draw data points: observed class by shape + ink, contrasting edge.
    if (points && effBounds) {
      const { X, y } = points;
      const { x_min, x_max, y_min, y_max } = effBounds;
      const xRange = x_max - x_min;
      const yRange = y_max - y_min;
      const highlighted = new Set(highlightPointIndices ?? []);

      X.forEach((point, i) => {
        if (!point || !Number.isFinite(point[0]) || !Number.isFinite(point[1])) return;
        const px = destX + ((point[0] - x_min) / xRange) * destW;
        const py = destY + destH - ((point[1] - y_min) / yRange) * destH;
        const label = y[i];
        const shape = labShapeForClass(label);

        // Selection halo / mistake ring (drawn first so the mark stays on top)
        if (selectedPointIndex === i) {
          ctx.beginPath();
          ctx.arc(px, py, 9, 0, Math.PI * 2);
          ctx.strokeStyle = theme.boundary;
          ctx.lineWidth = 2;
          ctx.stroke();
        } else if (highlighted.has(i)) {
          ctx.beginPath();
          ctx.arc(px, py, 8, 0, Math.PI * 2);
          ctx.strokeStyle = theme.errorAccent;
          ctx.lineWidth = 2;
          ctx.stroke();
        }

        traceLabMarker(ctx, shape, px, py, 5);
        ctx.fillStyle = labClassInk(label, dark);
        ctx.fill();
        ctx.strokeStyle = theme.plot;
        ctx.lineWidth = 1.25;
        ctx.stroke();
      });
    }

    ctx.restore();

    // Draw axis labels
    drawAxisLabels(ctx);

    // Draw legend (skipped when the host renders an HTML legend)
    drawLegend(ctx);
  }, [gridRows, gridColumns, contourLines, points, effBounds, destX, destY, destW, destH, drawAxisLabels, drawLegend, theme, dark, selectedPointIndex, highlightPointIndices, highContrast]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const prevGrid = prevGridRef.current;
    prevGridRef.current = grid;
    const motionQuery = typeof window.matchMedia === "function"
      ? window.matchMedia("(prefers-reduced-motion: reduce)")
      : null;
    const cancelAnimation = () => {
      if (animRef.current !== null) {
        cancelAnimationFrame(animRef.current);
        animRef.current = null;
      }
    };
    // Crisp backing store at device pixel ratio (hit tests already scale by
    // canvas.width / canvas.clientWidth, so geometry is unchanged).
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    const applyDprTransform = () => ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const hasAnyPoints = !!points?.X?.some(
      (p) => p && Number.isFinite(p[0]) && Number.isFinite(p[1]),
    );
    const drawCurrentGrid = () => {
      cancelAnimation();
      applyDprTransform();
      ctx.clearRect(0, 0, width, height);
      if (hasDrawableGrid(grid)) drawGrid(ctx, grid, 1);
      drawOverlays(ctx);
      if (!hasDrawableGrid(grid) && !hasAnyPoints) {
        ctx.font = "12px sans-serif";
        ctx.fillStyle = theme.muted;
        ctx.textAlign = "center";
        ctx.fillText(
          "No plotted data in this result — run an experiment to see the graph.",
          PAD_LEFT + plotW / 2,
          PAD_TOP + plotH / 2,
          Math.max(0, plotW),
        );
      }
    };

    if (!motionQuery?.matches && prevGrid && hasDrawableGrid(prevGrid) && hasDrawableGrid(grid) && prevGrid.length === grid.length && prevGrid[0].length === grid[0].length) {
      const duration = 300;
      const startTime = performance.now();

      cancelAnimation();

      const animate = (now: number) => {
        const elapsed = now - startTime;
        const t = Math.min(1, elapsed / duration);
        const eased = 1 - Math.pow(1 - t, 3);

        applyDprTransform();
        ctx.clearRect(0, 0, width, height);
        drawGrid(ctx, prevGrid, 1 - eased);
        drawGrid(ctx, grid, eased);
        drawOverlays(ctx);

        if (t < 1) {
          animRef.current = requestAnimationFrame(animate);
        } else {
          animRef.current = null;
        }
      };
      animRef.current = requestAnimationFrame(animate);
    } else {
      drawCurrentGrid();
    }

    const handleMotionPreferenceChange = (event: MediaQueryListEvent) => {
      if (event.matches) drawCurrentGrid();
    };
    motionQuery?.addEventListener("change", handleMotionPreferenceChange);

    return () => {
      motionQuery?.removeEventListener("change", handleMotionPreferenceChange);
      cancelAnimation();
    };
  }, [grid, points, drawGrid, drawOverlays, width, height, canvasRef, plotW, plotH, theme]);

  const handlePointerMove = (event: React.PointerEvent<HTMLCanvasElement>) => {
    handlePanPointerMove(event);
    const next = getCellFromPointer(event);
    setHoveredCell((current) => current?.row === next?.row && current?.column === next?.column ? current : next);
  };
  const handlePointerLeave = () => setHoveredCell(null);

  /** Nearest plotted point within a forgiving touch radius, in canvas pixels. */
  const getPointFromPointer = useCallback((event: React.MouseEvent<HTMLCanvasElement>): number | null => {
    if (!points || !effBounds || destW <= 0 || destH <= 0) return null;
    const rect = event.currentTarget.getBoundingClientRect();
    const canvas = event.currentTarget;
    if (canvas.clientWidth <= 0 || canvas.clientHeight <= 0) return null;
    const x = (event.clientX - rect.left - canvas.clientLeft) * (canvas.width / canvas.clientWidth);
    const y = (event.clientY - rect.top - canvas.clientTop) * (canvas.height / canvas.clientHeight);
    const { X } = points;
    const { x_min, x_max, y_min, y_max } = effBounds;
    const xRange = x_max - x_min;
    const yRange = y_max - y_min;
    let best: number | null = null;
    let bestDistance = 16;
    X.forEach((point, i) => {
      const px = destX + ((point[0] - x_min) / xRange) * destW;
      const py = destY + destH - ((point[1] - y_min) / yRange) * destH;
      const distance = Math.hypot(px - x, py - y);
      if (distance <= bestDistance) {
        bestDistance = distance;
        best = i;
      }
    });
    return best;
  }, [points, effBounds, destX, destY, destW, destH]);

  // Pan/zoom (§5 dense plots): wheel zooms around the pointer, drag pans,
  // +/-/0 keys zoom/reset. A drag past a few pixels suppresses click select.
  const panRef = React.useRef<{ startX: number; startY: number; view: ViewWindow | null; moved: boolean } | null>(null);
  const pannedRef = React.useRef(false);
  const zoomAround = React.useCallback((centerX: number, centerY: number, factor: number) => {
    if (!baseBounds) return;
    const current = viewWindow ?? { x0: baseBounds.x_min, x1: baseBounds.x_max, y0: baseBounds.y_min, y1: baseBounds.y_max };
    const spanX = (current.x1 - current.x0) * factor;
    const spanY = (current.y1 - current.y0) * factor;
    setViewWindow(clampViewWindow({ x0: centerX - spanX / 2, x1: centerX + spanX / 2, y0: centerY - spanY / 2, y1: centerY + spanY / 2 }));
  }, [baseBounds, viewWindow, clampViewWindow]);
  React.useEffect(() => {
    if (!zoomable) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onWheel = (event: WheelEvent) => {
      if (!effBounds || destW <= 0 || destH <= 0) return;
      event.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / canvas.clientWidth;
      const scaleY = canvas.height / canvas.clientHeight;
      const x = (event.clientX - rect.left - canvas.clientLeft) * scaleX;
      const y = (event.clientY - rect.top - canvas.clientTop) * scaleY;
      const fx = (x - destX) / destW;
      const fy = (y - destY) / destH;
      const centerX = effBounds.x_min + fx * (effBounds.x_max - effBounds.x_min);
      const centerY = effBounds.y_max - fy * (effBounds.y_max - effBounds.y_min);
      zoomAround(centerX, centerY, event.deltaY < 0 ? 1 / 1.2 : 1.2);
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, [zoomable, effBounds, destX, destY, destW, destH, zoomAround, canvasRef]);
  const handlePanPointerDown = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (!zoomable || event.button !== 0) return;
    pannedRef.current = false;
    panRef.current = { startX: event.clientX, startY: event.clientY, view: viewWindow, moved: false };
  };
  const handlePanPointerMove = (event: React.PointerEvent<HTMLCanvasElement>) => {
    const pan = panRef.current;
    if (!zoomable || !pan || !effBounds || destW <= 0 || destH <= 0) return;
    const dx = event.clientX - pan.startX;
    const dy = event.clientY - pan.startY;
    if (!pan.moved && Math.hypot(dx, dy) < 4) return;
    pan.moved = true;
    pannedRef.current = true;
    const base = pan.view ?? (baseBounds ? { x0: baseBounds.x_min, x1: baseBounds.x_max, y0: baseBounds.y_min, y1: baseBounds.y_max } : null);
    if (!base) return;
    const spanX = base.x1 - base.x0;
    const spanY = base.y1 - base.y0;
    const shiftX = (dx / destW) * spanX;
    const shiftY = (dy / destH) * spanY;
    setViewWindow(clampViewWindow({ x0: base.x0 - shiftX, x1: base.x1 - shiftX, y0: base.y0 + shiftY, y1: base.y1 + shiftY }));
  };
  const handlePanPointerUp = () => {
    panRef.current = null;
  };

  /** Arrow keys walk plotted rows without hundreds of tab stops (§7). */
  const handleCanvasKeyDown = (event: React.KeyboardEvent<HTMLCanvasElement>) => {
    if (zoomable && (event.key === "+" || event.key === "=" || event.key === "-" || event.key === "_")) {
      event.preventDefault();
      const bounds = effBounds ?? baseBounds;
      if (bounds) {
        zoomAround((bounds.x_min + bounds.x_max) / 2, (bounds.y_min + bounds.y_max) / 2, event.key === "+" || event.key === "=" ? 1 / 1.25 : 1.25);
      }
      return;
    }
    if (zoomable && event.key === "0") {
      event.preventDefault();
      setViewWindow(null);
      return;
    }
    if (!onPointSelect || !points || points.y.length === 0) return;
    const total = points.y.length;
    const current = selectedPointIndex ?? 0;
    let next: number | null = null;
    if (event.key === "ArrowRight" || event.key === "ArrowDown") next = current + 1;
    else if (event.key === "ArrowLeft" || event.key === "ArrowUp") next = current - 1;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = total - 1;
    else if (event.key === "Escape") {
      event.preventDefault();
      onPointSelect(-1);
      return;
    } else return;
    event.preventDefault();
    onPointSelect(Math.max(0, Math.min(total - 1, next)));
  };

  const handlePointerClick = (event: React.MouseEvent<HTMLCanvasElement>) => {
    if (pannedRef.current) {
      pannedRef.current = false;
      panRef.current = null;
      return;
    }
    // A clicked plotted point selects that row (point inspector); clicks
    // elsewhere keep the numeric grid-cell inspection behaviour.
    if (onPointSelect) {
      const index = getPointFromPointer(event);
      if (index !== null) {
        onPointSelect(index);
        return;
      }
    }
    const cell = getCellFromPointer(event);
    if (!cell) return;
    setSelectedCell(cell);
    setAnnouncedDescription(getCellDescription(cell));
  };
  const handleCellSelector = (axis: "row" | "column", value: number) => {
    const next = clampCell({ ...selected, [axis]: value });
    setSelectedCell(next);
    setHoveredCell(null);
    setAnnouncedDescription(getCellDescription(next));
  };

  return (
    <>
    <canvas
      ref={canvasRef}
      width={width}
      height={height}
      role="img"
      aria-label={ariaLabel ?? (vizMetadata?.pca_applied
        ? `Scientific heatmap projected from ${vizMetadata.original_features} scaled features onto principal components one and two.`
        : vizMetadata?.feature_names?.length === 2
          ? `Scientific heatmap using scaled ${vizMetadata.feature_names[0]} horizontally and scaled ${vizMetadata.feature_names[1]} vertically.`
          : "Scientific heatmap visualization; see nearby explanation for meaning.")}
      onPointerDown={zoomable ? handlePanPointerDown : undefined}
      onPointerMove={inspectable ? handlePointerMove : undefined}
      onPointerUp={zoomable ? handlePanPointerUp : undefined}
      onPointerLeave={inspectable ? handlePointerLeave : undefined}
      onDoubleClick={zoomable ? () => setViewWindow(null) : undefined}
      onClick={inspectable || onPointSelect ? handlePointerClick : undefined}
      onKeyDown={onPointSelect || zoomable ? handleCanvasKeyDown : undefined}
      tabIndex={onPointSelect || zoomable ? 0 : undefined}
      title={zoomable
        ? "Drag to pan, scroll or +/− to zoom, double-click or 0 to reset. Arrow keys move between plotted rows."
        : onPointSelect ? "Arrow keys move between plotted rows; Escape clears the selection" : undefined}
      className={`rounded-lg border border-border block${inspectable ? " cursor-crosshair" : ""}`}
      style={{ width, height, imageRendering: "auto" }}
    />
    {inspectable && gridRows > 0 && gridColumns > 0 && <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-2 text-xs" role="group" aria-label="Numeric heatmap inspector">
      <span className="font-medium">Inspect grid values</span>
      <label className="flex items-center gap-2">Row
        <input type="range" min={1} max={gridRows} step={1} value={selected.row + 1}
          aria-label={`Grid row, ${selected.row + 1} of ${gridRows}`}
          aria-describedby={selectedCellDescriptionId}
          onChange={(event) => handleCellSelector("row", Number(event.target.value) - 1)} />
        <span className="font-mono">{selected.row + 1}/{gridRows}</span>
      </label>
      <label className="flex items-center gap-2">Column
        <input type="range" min={1} max={gridColumns} step={1} value={selected.column + 1}
          aria-label={`Grid column, ${selected.column + 1} of ${gridColumns}`}
          aria-describedby={selectedCellDescriptionId}
          onChange={(event) => handleCellSelector("column", Number(event.target.value) - 1)} />
        <span className="font-mono">{selected.column + 1}/{gridColumns}</span>
      </label>
      <output className="min-w-48" aria-label="Inspected heatmap value">{getCellDescription(inspectedCell)}</output>
      <span id={selectedCellDescriptionId} className="sr-only">Selected cell: {getCellDescription(selected)}</span>
      <span className="sr-only" aria-live="polite" aria-atomic="true">{announcedDescription}</span>
    </div>}
    </>
  );
});
