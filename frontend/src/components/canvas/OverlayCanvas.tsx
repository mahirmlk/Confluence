"use client";

import React, { useRef, useEffect } from "react";
import { getLabTheme, isDarkMode, labClassInk } from "@confluence/visualization/lab-theme";
import { sanitizeGrid, hasDrawableGrid } from "./plot-model";

interface OverlayCanvasProps {
  grid1: number[][];
  grid2: number[][];
  contourLines1?: number[][][];
  contourLines2?: number[][][];
  width: number;
  height: number;
}

export function OverlayCanvas({
  grid1,
  grid2,
  contourLines1 = [],
  contourLines2 = [],
  width,
  height,
}: OverlayCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const dark = isDarkMode();
    const theme = getLabTheme(dark);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = theme.plot;
    ctx.fillRect(0, 0, width, height);

    const g1 = sanitizeGrid(grid1);
    const g2 = sanitizeGrid(grid2);
    if (!hasDrawableGrid(g1) || !hasDrawableGrid(g2)) {
      ctx.font = "12px sans-serif";
      ctx.fillStyle = theme.muted;
      ctx.textAlign = "center";
      ctx.fillText(
        "No plotted data in this result — run an experiment to see the graph.",
        width / 2,
        height / 2,
        Math.max(0, width - 20),
      );
      return;
    }
    const safe1 = g1!;
    const safe2 = g2!;
    const rows = Math.min(safe1.length, safe2.length);
    const cols = Math.min(safe1[0].length, safe2[0].length);
    const imageData = ctx.createImageData(cols, rows);

    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const v1 = Math.max(0, Math.min(1, safe1[rows - 1 - y][x]));
        const v2 = Math.max(0, Math.min(1, safe2[rows - 1 - y][x]));
        const diff = Math.abs(v1 - v2);
        const idx = (y * cols + x) * 4;

        const agree = diff < 0.1;
        if (agree) {
          const avg = (v1 + v2) / 2;
          const gray = Math.round(180 + 75 * (1 - avg));
          imageData.data[idx] = gray;
          imageData.data[idx + 1] = gray;
          imageData.data[idx + 2] = gray;
          imageData.data[idx + 3] = 150;
        } else {
          // Lab inks: disagreement blends class-0 vs class-1 fields; the
          // dashed/solid contours below keep the pair separable in greyscale.
          const ink0 = labClassInk(0, dark);
          const ink1 = labClassInk(1, dark);
          const r0 = Number.parseInt(ink0.slice(1, 3), 16);
          const g0 = Number.parseInt(ink0.slice(3, 5), 16);
          const b0 = Number.parseInt(ink0.slice(5, 7), 16);
          const r1 = Number.parseInt(ink1.slice(1, 3), 16);
          const g1 = Number.parseInt(ink1.slice(3, 5), 16);
          const b1 = Number.parseInt(ink1.slice(5, 7), 16);
          imageData.data[idx] = Math.round(r0 * (1 - v1) + r1 * v1);
          imageData.data[idx + 1] = Math.round(g0 * (1 - v1) + g1 * v1);
          imageData.data[idx + 2] = Math.round(b0 * (1 - v2) + b1 * v2);
          imageData.data[idx + 3] = 190;
        }
      }
    }

    const offscreen = document.createElement("canvas");
    offscreen.width = cols;
    offscreen.height = rows;
    offscreen.getContext("2d")!.putImageData(imageData, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(offscreen, 0, 0, width, height);

    const drawContours = (contours: number[][][], color: string, dash: number[]) => {
      if (cols < 2 || rows < 2) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.setLineDash(dash);
      contours.forEach((contour) => {
        if (contour.length < 2) return;
        ctx.beginPath();
        contour.forEach((point, i) => {
          if (!Number.isFinite(point[0]) || !Number.isFinite(point[1])) return;
          const px = (point[1] / (cols - 1)) * width;
          const py = ((rows - 1 - point[0]) / (rows - 1)) * height;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      });
      ctx.setLineDash([]);
    };

    drawContours(contourLines1, labClassInk(0, dark), []);
    drawContours(contourLines2, labClassInk(1, dark), [4, 4]);

  }, [grid1, grid2, contourLines1, contourLines2, width, height]);

  return (
    <canvas
      ref={canvasRef}
      width={width}
      height={height}
      style={{ width, height }}
      className="rounded-lg border border-border block max-w-full h-auto"
    />
  );
}
