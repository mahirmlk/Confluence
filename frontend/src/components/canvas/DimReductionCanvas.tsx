"use client";

import React, { useRef, useEffect, useCallback } from "react";
import { getLabTheme, isDarkMode, labClassInk, labShapeForClass, traceLabMarker } from "@confluence/visualization/lab-theme";
import { boundsFromPoints } from "./plot-model";

interface DimReductionCanvasProps {
  embedding: number[][];
  points?: { X: number[][]; y: number[] };
  width: number;
  height: number;
  info?: Record<string, unknown> & { class_names?: string[] };
}

// Colour source (true class or cluster) uses the semantic lab palette with
// shape-encoded markers; the method name and variance stay in the labels.

const PAD_LEFT = 60;
const PAD_BOTTOM = 40;
const PAD_TOP = 10;
const PAD_RIGHT = 10;

export function DimReductionCanvas({
  embedding,
  points,
  width,
  height,
  info,
}: DimReductionCanvasProps) {
  const dark = isDarkMode();
  const theme = getLabTheme(dark);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const plotW = width - PAD_LEFT - PAD_RIGHT;
  const plotH = height - PAD_TOP - PAD_BOTTOM;

  const drawLegend = useCallback((ctx: CanvasRenderingContext2D) => {
    if (!points) return;
    const uniqueLabels = [...new Set(points.y)].sort((a, b) => a - b);
    if (uniqueLabels.length === 0) return;

    const classNamesList = (info?.class_names as string[]) ?? [];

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
    ctx.fillText("Classes", legendX, legendY + 8);
    legendY += 22;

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
      ctx.fillText(name, legendX + 16, legendY);
      legendY += itemHeight;
    });

    ctx.restore();
  }, [points, plotW, info, theme, dark]);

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

    // Background
    ctx.fillStyle = theme.plot;
    ctx.fillRect(0, 0, width, height);

    // 1D embeddings (e.g. LDA with two classes) have no second coordinate:
    // render them as a horizontal strip on y=0 instead of NaN pixels.
    const coords = (embedding ?? []).map((p) => [
      p && Number.isFinite(p[0]) ? p[0] : Number.NaN,
      p && Number.isFinite(p[1]) ? p[1] : 0,
    ]);
    const bounds = boundsFromPoints(coords.filter((c) => Number.isFinite(c[0])));
    if (!bounds) {
      ctx.font = "12px sans-serif";
      ctx.fillStyle = theme.muted;
      ctx.textAlign = "center";
      ctx.fillText(
        "No plotted data in this result — run an experiment to see the graph.",
        PAD_LEFT + plotW / 2,
        PAD_TOP + plotH / 2,
        Math.max(0, plotW),
      );
      return;
    }
    const { x_min: xMin, x_max: xMax, y_min: yMin, y_max: yMax } = bounds;
    const xRange = xMax - xMin;
    const yRange = yMax - yMin;
    // Uniform letterbox so embedding distances keep one scale on both axes.
    const fitScale = Math.min(plotW / xRange, plotH / yRange);
    const destW = xRange * fitScale;
    const destH = yRange * fitScale;
    const destX = PAD_LEFT + Math.max(0, (plotW - destW) / 2);
    const destY = PAD_TOP + Math.max(0, (plotH - destH) / 2);
    const formatTick = (value: number) => Number.parseFloat(value.toPrecision(3)).toString();

    // Axis lines + numeric ticks in component units
    ctx.strokeStyle = theme.rule;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(destX, destY);
    ctx.lineTo(destX, destY + destH);
    ctx.lineTo(destX + destW, destY + destH);
    ctx.stroke();
    ctx.font = "10px sans-serif";
    ctx.fillStyle = theme.muted;
    for (let i = 0; i <= 4; i += 1) {
      const fraction = i / 4;
      ctx.textAlign = "center";
      ctx.fillText(formatTick(xMin + fraction * xRange), destX + fraction * destW, destY + destH + 16, 64);
      ctx.textAlign = "right";
      ctx.fillText(formatTick(yMin + fraction * yRange), destX - 6, destY + destH - fraction * destH + 3, 52);
    }

    // Points with improved visibility (observed class = shape + ink)
    coords.forEach((point, i) => {
      if (!Number.isFinite(point[0]) || !Number.isFinite(point[1])) return;
      const px = destX + ((point[0] - xMin) / xRange) * destW;
      const py = destY + destH - ((point[1] - yMin) / yRange) * destH;
      const label = points?.y[i] ?? 0;
      traceLabMarker(ctx, labShapeForClass(label), px, py, 5);
      ctx.fillStyle = labClassInk(label, dark);
      ctx.fill();
      ctx.strokeStyle = theme.plot;
      ctx.lineWidth = 1.25;
      ctx.stroke();
    });

    // Axis labels
    ctx.fillStyle = theme.muted;
    ctx.font = "12px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Component 1", PAD_LEFT + plotW / 2, height - 6);

    ctx.save();
    ctx.translate(14, PAD_TOP + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Component 2", 0, 0);
    ctx.restore();

    // Variance info
    if (info?.explained_variance) {
      const variance = info.explained_variance as number[];
      ctx.fillStyle = theme.text;
      ctx.font = "11px monospace";
      ctx.textAlign = "left";
      ctx.fillText(
        `Var: ${variance.map((v) => `${(v * 100).toFixed(1)}%`).join(", ")}`,
        PAD_LEFT + 4, PAD_TOP + 14
      );
    }

    drawLegend(ctx);
  }, [embedding, points, width, height, info, plotW, plotH, drawLegend, theme, dark]);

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
