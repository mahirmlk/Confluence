"use client";

import React, { useRef, useEffect, useCallback, forwardRef } from "react";
import { CLASS_COLORS, CLASS_COLOR_HEX, regressionColormap } from "@confluence/visualization/colors";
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
}

const defaultColormap = (value: number): [number, number, number] => {
  const rounded = Math.round(value);
  if (Math.abs(value - rounded) < 0.01 && rounded >= 0 && rounded < CLASS_COLORS.length) {
    return CLASS_COLORS[rounded];
  }
  const clamped = Math.max(0, Math.min(1, value));
  const r = Math.round(59 + 196 * (1 - clamped));
  const g = Math.round(130 + 125 * (1 - clamped));
  const b = Math.round(246 - 100 * (1 - clamped));
  return [r, g, b];
};

function gridToImageData(grid: number[][], colormap: (v: number) => [number, number, number]): ImageData {
  const rows = grid.length;
  const cols = grid[0].length;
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
    grid,
    contourLines = [],
    points,
    gridBounds,
    width,
    height,
    colormap = defaultColormap,
    vizMetadata,
    ariaLabel,
    inspectable = false,
  },
  ref
) {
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
  const gridRows = grid.length;
  const gridColumns = grid[0]?.length ?? 0;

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
    const coordinates = gridBounds
      ? `; x ${String(gridBounds.x_min + ((bounded.column + 0.5) / gridColumns) * (gridBounds.x_max - gridBounds.x_min))}, y ${String(gridBounds.y_min + ((bounded.row + 0.5) / gridRows) * (gridBounds.y_max - gridBounds.y_min))}`
      : "";
    return `Grid row ${bounded.row + 1}, column ${bounded.column + 1}${coordinates}; plotted value ${String(value)}.`;
  }, [clampCell, grid, gridBounds, gridColumns, gridRows]);

  const getCellFromPointer = useCallback((event: CanvasPointEvent): GridCell | null => {
    if (gridRows === 0 || gridColumns === 0 || plotW <= 0 || plotH <= 0) return null;
    const rect = event.currentTarget.getBoundingClientRect();
    const canvas = event.currentTarget;
    if (canvas.clientWidth <= 0 || canvas.clientHeight <= 0) return null;
    const x = (event.clientX - rect.left - canvas.clientLeft) * (canvas.width / canvas.clientWidth);
    const y = (event.clientY - rect.top - canvas.clientTop) * (canvas.height / canvas.clientHeight);
    if (x < PAD_LEFT || x >= PAD_LEFT + plotW || y < PAD_TOP || y >= PAD_TOP + plotH) return null;
    const column = Math.min(gridColumns - 1, Math.floor(((x - PAD_LEFT) / plotW) * gridColumns));
    const displayedRow = Math.min(gridRows - 1, Math.floor(((y - PAD_TOP) / plotH) * gridRows));
    // The rendered ImageData flips rows vertically; map the inspected pixel back to its source grid row.
    return { row: gridRows - 1 - displayedRow, column };
  }, [gridColumns, gridRows, plotH, plotW]);

  const drawGrid = useCallback((ctx: CanvasRenderingContext2D, g: number[][], alpha: number) => {
    if (!g.length) return;
    const rows = g.length;
    const cols = g[0].length;
    const imageData = gridToImageData(g, colormap);
    const offscreen = document.createElement("canvas");
    offscreen.width = cols;
    offscreen.height = rows;
    offscreen.getContext("2d")!.putImageData(imageData, 0, 0);
    ctx.globalAlpha = alpha;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(offscreen, PAD_LEFT, PAD_TOP, plotW, plotH);
    ctx.globalAlpha = 1;
  }, [plotW, plotH, colormap]);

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
    ctx.font = "11px monospace";
    ctx.fillStyle = "#6b7280";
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

    // Axis tick marks
    ctx.strokeStyle = "#9ca3af";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(PAD_LEFT, PAD_TOP);
    ctx.lineTo(PAD_LEFT, PAD_TOP + plotH);
    ctx.lineTo(PAD_LEFT + plotW, PAD_TOP + plotH);
    ctx.stroke();

    ctx.restore();
  }, [vizMetadata, plotW, plotH, height]);

  const drawLegend = useCallback((ctx: CanvasRenderingContext2D) => {
    if (!points) return;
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
    ctx.fillStyle = "rgba(255,255,255,0.92)";
    ctx.strokeStyle = "#e5e7eb";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(legendX - 6, legendY - 4, 124, legendHeight, 4);
    ctx.fill();
    ctx.stroke();

    // Title
    ctx.font = "bold 10px sans-serif";
    ctx.fillStyle = "#1f2937";
    ctx.textAlign = "left";
    ctx.fillText("Legend", legendX, legendY + 8);
    legendY += 22;

    // Class items
    ctx.font = "10px sans-serif";
    uniqueLabels.forEach((label) => {
      const color = CLASS_COLOR_HEX[label] ?? CLASS_COLOR_HEX[label % CLASS_COLOR_HEX.length];
      const name = classNamesList[label] ?? `Class ${label}`;

      ctx.beginPath();
      ctx.arc(legendX + 6, legendY - 3, 4, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.globalAlpha = 0.85;
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.strokeStyle = "rgba(255,255,255,0.9)";
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = "#1f2937";
      ctx.fillText(name.length > 18 ? `${name.slice(0, 17)}…` : name, legendX + 16, legendY, 104);
      legendY += itemHeight;
    });

    // Decision boundary indicator
    if (contourLines.length > 0) {
      ctx.strokeStyle = "rgba(0,0,0,0.3)";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(legendX, legendY - 3);
      ctx.lineTo(legendX + 12, legendY - 3);
      ctx.stroke();

      ctx.strokeStyle = "rgba(255,255,255,0.9)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(legendX, legendY - 3);
      ctx.lineTo(legendX + 12, legendY - 3);
      ctx.stroke();

      ctx.fillStyle = "#1f2937";
      ctx.font = "10px sans-serif";
      ctx.fillText("Boundary", legendX + 16, legendY);
    }

    ctx.restore();
  }, [points, contourLines, plotW, vizMetadata]);

  const drawOverlays = useCallback((ctx: CanvasRenderingContext2D) => {
    // Draw decision boundary contour (thicker, with shadow)
    if (contourLines.length > 0) {
      const rows = grid.length;
      const cols = grid[0]?.length ?? 0;

      // Shadow pass
      ctx.strokeStyle = "rgba(0,0,0,0.3)";
      ctx.lineWidth = 3.5;
      ctx.lineJoin = "round";
      contourLines.forEach((contour) => {
        if (contour.length < 2) return;
        ctx.beginPath();
        contour.forEach((point, i) => {
          const px = PAD_LEFT + (point[1] / (cols - 1)) * plotW;
          const py = PAD_TOP + ((rows - 1 - point[0]) / (rows - 1)) * plotH;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      });

      // Main line pass
      ctx.strokeStyle = "rgba(255,255,255,0.9)";
      ctx.lineWidth = 2.5;
      ctx.lineJoin = "round";
      contourLines.forEach((contour) => {
        if (contour.length < 2) return;
        ctx.beginPath();
        contour.forEach((point, i) => {
          const px = PAD_LEFT + (point[1] / (cols - 1)) * plotW;
          const py = PAD_TOP + ((rows - 1 - point[0]) / (rows - 1)) * plotH;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      });
    }

    // Draw data points (larger, with white outline)
    if (points && gridBounds) {
      const { X, y } = points;
      const { x_min, x_max, y_min, y_max } = gridBounds;
      const xRange = x_max - x_min;
      const yRange = y_max - y_min;

      X.forEach((point, i) => {
        const px = PAD_LEFT + ((point[0] - x_min) / xRange) * plotW;
        const py = PAD_TOP + plotH - ((point[1] - y_min) / yRange) * plotH;
        const color = CLASS_COLOR_HEX[y[i] % CLASS_COLOR_HEX.length];

        // White outline
        ctx.beginPath();
        ctx.arc(px, py, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(255,255,255,0.9)";
        ctx.fill();

        // Point fill
        ctx.beginPath();
        ctx.arc(px, py, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.globalAlpha = 0.85;
        ctx.fill();
        ctx.globalAlpha = 1;
      });
    }

    // Draw axis labels
    drawAxisLabels(ctx);

    // Draw legend
    drawLegend(ctx);
  }, [grid, contourLines, points, gridBounds, plotW, plotH, drawAxisLabels, drawLegend]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !grid.length) return;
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
    const drawCurrentGrid = () => {
      cancelAnimation();
      ctx.clearRect(0, 0, width, height);
      drawGrid(ctx, grid, 1);
      drawOverlays(ctx);
    };

    if (!motionQuery?.matches && prevGrid && prevGrid.length === grid.length && prevGrid[0].length === grid[0].length) {
      const duration = 300;
      const startTime = performance.now();

      cancelAnimation();

      const animate = (now: number) => {
        const elapsed = now - startTime;
        const t = Math.min(1, elapsed / duration);
        const eased = 1 - Math.pow(1 - t, 3);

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
  }, [grid, drawGrid, drawOverlays, width, height, canvasRef]);

  const handlePointerMove = (event: React.PointerEvent<HTMLCanvasElement>) => {
    const next = getCellFromPointer(event);
    setHoveredCell((current) => current?.row === next?.row && current?.column === next?.column ? current : next);
  };
  const handlePointerLeave = () => setHoveredCell(null);
  const handlePointerClick = (event: React.MouseEvent<HTMLCanvasElement>) => {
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
      onPointerMove={inspectable ? handlePointerMove : undefined}
      onPointerLeave={inspectable ? handlePointerLeave : undefined}
      onClick={inspectable ? handlePointerClick : undefined}
      className={`rounded-lg border border-border block${inspectable ? " cursor-crosshair" : ""}`}
      style={{ imageRendering: "auto" }}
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
