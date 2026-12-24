"use client";

import React, { useRef, useEffect, useCallback, useMemo } from "react";
import { getLabTheme, isDarkMode, labClassInk, labFieldRgb, labShapeForClass, traceLabMarker } from "@confluence/visualization/lab-theme";
import { sanitizeGrid, resolvePlotBounds, hasDrawableGrid } from "./plot-model";

interface VizMetadata {
  original_features: number;
  displayed_dimensions: number;
  scaled: boolean;
  pca_applied: boolean;
  explained_variance_ratio: number[] | null;
  total_variance_explained: number | null;
  class_names?: string[];
}

interface ClusteringCanvasProps {
  labelGrid: number[][];
  points?: { X: number[][]; y: number[] };
  sampleClusterLabels?: number[];
  gridBounds?: { x_min: number; x_max: number; y_min: number; y_max: number };
  width: number;
  height: number;
  vizMetadata?: VizMetadata | null;
}

// Cluster fields come from the semantic lab extras (design §5); cluster
// numbers are arbitrary, so IDs are matched before cross-fit linking.
const clusterFieldRgb = (label: number, dark: boolean): [number, number, number] =>
  label < 0 ? (dark ? [36, 38, 37] : [247, 243, 234]) : labFieldRgb(label, dark);

const PAD_LEFT = 60;
const PAD_BOTTOM = 40;
const PAD_TOP = 10;
const PAD_RIGHT = 10;

export function ClusteringCanvas({
  labelGrid,
  points,
  sampleClusterLabels,
  gridBounds,
  width,
  height,
  vizMetadata,
}: ClusteringCanvasProps) {
  const dark = isDarkMode();
  const theme = getLabTheme(dark);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const plotW = width - PAD_LEFT - PAD_RIGHT;
  const plotH = height - PAD_TOP - PAD_BOTTOM;
  const safeLabelGrid = useMemo(() => sanitizeGrid(labelGrid) ?? [], [labelGrid]);
  const resolvedBounds = useMemo(
    () => resolvePlotBounds(gridBounds, points?.X),
    [gridBounds, points],
  );
  // Uniform letterbox (shared with HeatmapCanvas) keeps cluster distances
  // in data units; ticks below state the ranges.
  const clusterXRange = resolvedBounds && resolvedBounds.x_max > resolvedBounds.x_min ? resolvedBounds.x_max - resolvedBounds.x_min : null;
  const clusterYRange = resolvedBounds && resolvedBounds.y_max > resolvedBounds.y_min ? resolvedBounds.y_max - resolvedBounds.y_min : null;
  const clusterScale = clusterXRange && clusterYRange && plotW > 0 && plotH > 0
    ? Math.min(plotW / clusterXRange, plotH / clusterYRange)
    : 1;
  const destW = clusterXRange ? clusterXRange * clusterScale : Math.max(0, plotW);
  const destH = clusterYRange ? clusterYRange * clusterScale : Math.max(0, plotH);
  const destX = PAD_LEFT + Math.max(0, (plotW - destW) / 2);
  const destY = PAD_TOP + Math.max(0, (plotH - destH) / 2);

  const drawAxisLabels = useCallback((ctx: CanvasRenderingContext2D) => {
    ctx.save();

    let xLabel = vizMetadata?.scaled ? "Scaled Feature 1" : "Feature 1";
    if (vizMetadata?.pca_applied && vizMetadata.explained_variance_ratio) {
      xLabel = `PC1 (${(vizMetadata.explained_variance_ratio[0] * 100).toFixed(1)}%)`;
    }
    ctx.font = "12px sans-serif";
    ctx.fillStyle = theme.muted;
    ctx.textAlign = "center";
    ctx.fillText(xLabel, PAD_LEFT + plotW / 2, height - 6);

    let yLabel = vizMetadata?.scaled ? "Scaled Feature 2" : "Feature 2";
    if (vizMetadata?.pca_applied && vizMetadata.explained_variance_ratio) {
      yLabel = `PC2 (${(vizMetadata.explained_variance_ratio[1] * 100).toFixed(1)}%)`;
    }
    ctx.save();
    ctx.translate(14, PAD_TOP + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();

    ctx.strokeStyle = theme.rule;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(destX, destY);
    ctx.lineTo(destX, destY + destH);
    ctx.lineTo(destX + destW, destY + destH);
    ctx.stroke();

    if (resolvedBounds && destW > 0 && destH > 0) {
      const formatTick = (value: number) => Number.parseFloat(value.toPrecision(3)).toString();
      ctx.font = "10px sans-serif";
      ctx.fillStyle = theme.muted;
      for (let i = 0; i <= 4; i += 1) {
        const fraction = i / 4;
        ctx.textAlign = "center";
        ctx.fillText(formatTick(resolvedBounds.x_min + fraction * (resolvedBounds.x_max - resolvedBounds.x_min)), destX + fraction * destW, destY + destH + 16, 64);
        ctx.textAlign = "right";
        ctx.fillText(formatTick(resolvedBounds.y_min + fraction * (resolvedBounds.y_max - resolvedBounds.y_min)), destX - 6, destY + destH - fraction * destH + 3, 52);
      }
    }

    ctx.restore();
  }, [vizMetadata, plotW, plotH, height, theme, resolvedBounds, destX, destY, destW, destH]);

  const drawLegend = useCallback((ctx: CanvasRenderingContext2D) => {
    if (!sampleClusterLabels) return;
    const uniqueLabels = [...new Set(sampleClusterLabels)].sort((a, b) => a - b);
    if (uniqueLabels.length === 0) return;

    ctx.save();

    const legendX = PAD_LEFT + plotW - 130;
    let legendY = PAD_TOP + 10;

    // Background
    const itemHeight = 16;
    const legendHeight = uniqueLabels.length * itemHeight + 22;
    ctx.fillStyle = theme.panel;
    ctx.globalAlpha = 0.94;
    ctx.strokeStyle = theme.rule;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(legendX - 6, legendY - 4, 124, legendHeight, 4);
    ctx.fill();
    ctx.stroke();
    ctx.globalAlpha = 1;

    ctx.font = "bold 10px sans-serif";
    ctx.fillStyle = theme.text;
    ctx.textAlign = "left";
    ctx.fillText("Clusters", legendX, legendY + 8);
    legendY += 22;

    ctx.font = "10px sans-serif";
    uniqueLabels.forEach((label) => {
      const name = label < 0 ? "Noise (×)" : `Cluster ${label}`;

      if (label < 0) {
        // Noise points are crosses, distinct from every cluster marker.
        ctx.strokeStyle = theme.muted;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(legendX + 2, legendY - 7);
        ctx.lineTo(legendX + 10, legendY + 1);
        ctx.moveTo(legendX + 10, legendY - 7);
        ctx.lineTo(legendX + 2, legendY + 1);
        ctx.stroke();
      } else {
        traceLabMarker(ctx, labShapeForClass(label), legendX + 6, legendY - 3, 4.5);
        ctx.fillStyle = labClassInk(label, dark);
        ctx.fill();
        ctx.strokeStyle = theme.plot;
        ctx.lineWidth = 1;
        ctx.stroke();
      }

      ctx.fillStyle = theme.text;
      ctx.fillText(name, legendX + 16, legendY);
      legendY += itemHeight;
    });

    ctx.restore();
  }, [sampleClusterLabels, plotW, theme, dark]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    // Draw background
    ctx.fillStyle = theme.plot;
    ctx.fillRect(PAD_LEFT, PAD_TOP, width, height);

    if (hasDrawableGrid(safeLabelGrid)) {
      const rows = safeLabelGrid.length;
      const cols = safeLabelGrid[0].length;

      const imageData = ctx.createImageData(cols, rows);
      for (let y = 0; y < rows; y++) {
        for (let x = 0; x < cols; x++) {
          const label = safeLabelGrid[rows - 1 - y][x];
          const idx = (y * cols + x) * 4;
          const [r, g, b] = clusterFieldRgb(label, dark);
          imageData.data[idx] = r;
          imageData.data[idx + 1] = g;
          imageData.data[idx + 2] = b;
          imageData.data[idx + 3] = label < 0 ? 200 : 180;
        }
      }

      const offscreen = document.createElement("canvas");
      offscreen.width = cols;
      offscreen.height = rows;
      const offCtx = offscreen.getContext("2d")!;
      offCtx.putImageData(imageData, 0, 0);

      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(offscreen, destX, destY, destW, destH);
    }

    // Draw points
    if (points && resolvedBounds) {
      const { X } = points;
      const { x_min, x_max, y_min, y_max } = resolvedBounds;
      const xRange = x_max - x_min;
      const yRange = y_max - y_min;

      X.forEach((point, i) => {
        if (!point || !Number.isFinite(point[0]) || !Number.isFinite(point[1])) return;
        const px = destX + ((point[0] - x_min) / xRange) * destW;
        const py = destY + destH - ((point[1] - y_min) / yRange) * destH;
        const cluster = sampleClusterLabels?.[i];
        // Old saved responses without fitted labels stay neutral instead of
        // implying that source ground-truth labels are predicted clusters.
        // Noise (label -1) draws as a cross; assigned points use lab shapes.
        if (cluster === undefined || cluster < 0) {
          ctx.strokeStyle = theme.muted;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(px - 4, py - 4);
          ctx.lineTo(px + 4, py + 4);
          ctx.moveTo(px + 4, py - 4);
          ctx.lineTo(px - 4, py + 4);
          ctx.stroke();
          return;
        }
        traceLabMarker(ctx, labShapeForClass(cluster), px, py, 5);
        ctx.fillStyle = labClassInk(cluster, dark);
        ctx.fill();
        ctx.strokeStyle = theme.plot;
        ctx.lineWidth = 1.25;
        ctx.stroke();
      });
    }

    if (
      !hasDrawableGrid(safeLabelGrid) &&
      !points?.X?.some((p) => p && Number.isFinite(p[0]) && Number.isFinite(p[1]))
    ) {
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

    drawAxisLabels(ctx);
    drawLegend(ctx);
  }, [safeLabelGrid, points, sampleClusterLabels, resolvedBounds, width, height, destX, destY, destW, destH, plotW, plotH, drawAxisLabels, drawLegend, theme, dark]);

  return (
    <canvas
      ref={canvasRef}
      width={width}
      height={height}
      style={{ width, height }}
      className="rounded-lg border border-border block"
    />
  );
}
