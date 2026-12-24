"use client";

import React, { useRef, useCallback, useState, useEffect, useMemo } from "react";
import { getLabTheme, isDarkMode, labClassInk, labShapeForClass, traceLabMarker } from "@confluence/visualization/lab-theme";
import { boundsFromPoints, expandDegenerateBounds } from "./plot-model";

interface Point {
  x: number;
  y: number;
  label: number;
}

interface PointEditorProps {
  width: number;
  height: number;
  nClasses: number;
  points: Point[];
  onPointsChange: (points: Point[]) => void;
  gridBounds?: { x_min: number; x_max: number; y_min: number; y_max: number };
}

/**
 * Draw-points editor (ML_LAB_DESIGN §4 Create): click/tap to place, Undo,
 * Clear with recovery, class selection, and keyboard-accessible numeric
 * coordinate entry. Markers use the semantic lab shapes/inks.
 */
export function PointEditor({
  width,
  height,
  nClasses,
  points,
  onPointsChange,
  gridBounds: gridBoundsProp = { x_min: -5, x_max: 5, y_min: -5, y_max: 5 },
}: PointEditorProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [activeClass, setActiveClass] = useState(0);
  const [eraseMode, setEraseMode] = useState(false);
  const [entryX, setEntryX] = useState("");
  const [entryY, setEntryY] = useState("");
  const [entryError, setEntryError] = useState("");
  const [canUndo, setCanUndo] = useState(false);
  const historyRef = useRef<Point[][]>([]);
  const dark = isDarkMode();
  const theme = getLabTheme(dark);
  // Fit generated/uploaded points that fall outside the drawn window (for
  // example swiss-roll coordinates beyond ±5) so every point stays visible;
  // click mapping below uses the same effective bounds.
  const effectiveBounds = useMemo(() => {
    const base = expandDegenerateBounds(gridBoundsProp);
    const pointsBounds = boundsFromPoints(points.map((p) => [p.x, p.y]));
    if (!pointsBounds) return base;
    return expandDegenerateBounds({
      x_min: Math.min(base.x_min, pointsBounds.x_min),
      x_max: Math.max(base.x_max, pointsBounds.x_max),
      y_min: Math.min(base.y_min, pointsBounds.y_min),
      y_max: Math.max(base.y_max, pointsBounds.y_max),
    });
  }, [gridBoundsProp, points]);
  const gridBounds = effectiveBounds;

  const commitPoints = useCallback((next: Point[]) => {
    historyRef.current = [...historyRef.current.slice(-49), points];
    setCanUndo(true);
    onPointsChange(next);
  }, [points, onPointsChange]);

  const undoPoints = useCallback(() => {
    const previous = historyRef.current.pop();
    if (!previous) return;
    setCanUndo(historyRef.current.length > 0);
    onPointsChange(previous);
  }, [onPointsChange]);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, width, height);

    ctx.fillStyle = theme.plot;
    ctx.fillRect(0, 0, width, height);

    ctx.strokeStyle = theme.rule;
    ctx.lineWidth = 0.5;
    const gridSize = 20;
    for (let x = 0; x <= width; x += gridSize) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    }
    for (let y = 0; y <= height; y += gridSize) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }

    const { x_min, x_max, y_min, y_max } = gridBounds;
    const xRange = x_max - x_min;
    const yRange = y_max - y_min;

    points.forEach((pt) => {
      const px = ((pt.x - x_min) / xRange) * width;
      const py = height - ((pt.y - y_min) / yRange) * height;
      traceLabMarker(ctx, labShapeForClass(pt.label), px, py, 5);
      ctx.fillStyle = labClassInk(pt.label, dark);
      ctx.fill();
      ctx.strokeStyle = theme.plot;
      ctx.lineWidth = 1.25;
      ctx.stroke();
    });
  }, [width, height, points, gridBounds, theme, dark]);

  useEffect(() => { draw(); }, [draw]);

  const addOrRemoveAt = useCallback((clientX: number, clientY: number, isErase: boolean) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;

    const { x_min, x_max, y_min, y_max } = gridBounds;
    const xRange = x_max - x_min;
    const yRange = y_max - y_min;

    const dataX = (px / rect.width) * xRange + x_min;
    const dataY = ((rect.height - py) / rect.height) * yRange + y_min;

    if (isErase) {
      const threshold = Math.max(xRange, yRange) * 0.05;
      const closest = points.reduce<{ idx: number; dist: number } | null>((best, pt, idx) => {
        const dist = Math.hypot(pt.x - dataX, pt.y - dataY);
        if (dist < threshold && (!best || dist < best.dist)) return { idx, dist };
        return best;
      }, null);
      if (closest) commitPoints(points.filter((_, i) => i !== closest.idx));
    } else {
      commitPoints([...points, { x: dataX, y: dataY, label: activeClass }]);
    }
  }, [points, activeClass, gridBounds, commitPoints]);

  const handleClick = useCallback((e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;

    const { x_min, x_max, y_min, y_max } = gridBounds;
    const xRange = x_max - x_min;
    const yRange = y_max - y_min;

    const dataX = (px / width) * xRange + x_min;
    const dataY = ((height - py) / height) * yRange + y_min;

    if (e.button === 2 || eraseMode) {
      e.preventDefault();
      const threshold = Math.max(xRange, yRange) * 0.03;
      const closest = points.reduce<{ idx: number; dist: number } | null>((best, pt, idx) => {
        const dist = Math.hypot(pt.x - dataX, pt.y - dataY);
        if (dist < threshold && (!best || dist < best.dist)) return { idx, dist };
        return best;
      }, null);
      if (closest) commitPoints(points.filter((_, i) => i !== closest.idx));
    } else {
      commitPoints([...points, { x: dataX, y: dataY, label: activeClass }]);
    }
  }, [points, activeClass, gridBounds, width, height, commitPoints, eraseMode]);

  const handleContextMenu = useCallback((e: React.MouseEvent) => {
    e.preventDefault();
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;

    const { x_min, x_max, y_min, y_max } = gridBounds;
    const xRange = x_max - x_min;
    const yRange = y_max - y_min;
    const dataX = (px / width) * xRange + x_min;
    const dataY = ((height - py) / height) * yRange + y_min;

    const threshold = Math.max(xRange, yRange) * 0.03;
    const closest = points.reduce<{ idx: number; dist: number } | null>((best, pt, idx) => {
      const dist = Math.hypot(pt.x - dataX, pt.y - dataY);
      if (dist < threshold && (!best || dist < best.dist)) return { idx, dist };
      return best;
    }, null);
    if (closest) commitPoints(points.filter((_, i) => i !== closest.idx));
  }, [points, gridBounds, width, height, commitPoints]);

  const addTypedPoint = () => {
    const x = Number.parseFloat(entryX);
    const y = Number.parseFloat(entryY);
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      setEntryError("Enter both coordinates as numbers, for example x = 1.5, y = −2.");
      return;
    }
    const { x_min, x_max, y_min, y_max } = gridBounds;
    if (x < x_min || x > x_max || y < y_min || y > y_max) {
      setEntryError(`Coordinates must stay within x ${x_min}…${x_max}, y ${y_min}…${y_max} for this editor.`);
      return;
    }
    setEntryError("");
    commitPoints([...points, { x, y, label: activeClass }]);
    setEntryX("");
    setEntryY("");
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-foreground" id="point-editor-class-label">Class:</span>
        <div className="flex gap-1" role="group" aria-labelledby="point-editor-class-label">
          {Array.from({ length: nClasses }, (_, i) => (
            <button
              key={i}
              type="button"
              onClick={() => { setActiveClass(i); setEraseMode(false); }}
              aria-pressed={activeClass === i && !eraseMode}
              aria-label={`Place class ${i} points`}
              className={`inline-flex min-h-11 min-w-11 items-center justify-center rounded-full border-2 text-sm transition-[transform,border-color] duration-150 motion-reduce:transition-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${
                activeClass === i && !eraseMode ? "border-foreground scale-110" : "border-transparent"
              }`}
              style={{ color: labClassInk(i, dark) }}
            >
              <span aria-hidden="true">{labShapeForClass(i) === "diamond" ? "◆" : labShapeForClass(i) === "circle" ? "●" : labShapeForClass(i) === "square" ? "■" : labShapeForClass(i) === "triangle" ? "▲" : "✕"}</span>
            </button>
          ))}
        </div>
        <span className="ml-auto text-xs tabular-nums text-muted-foreground">
          {points.length} points
        </span>
      </div>
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          onClick={undoPoints}
          disabled={!canUndo}
          className="min-h-11 rounded-md border border-border px-3 py-1.5 text-xs font-medium transition-colors duration-150 hover:bg-accent disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          Undo
        </button>
        {points.length > 0 && (
          <button
            type="button"
            onClick={() => commitPoints([])}
            className="min-h-11 rounded-md border border-border px-3 py-1.5 text-xs font-medium text-muted-foreground transition-colors duration-150 hover:bg-accent hover:text-destructive focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            Clear (Undo restores)
          </button>
        )}
      </div>
      <form
        className="flex flex-wrap items-end gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          addTypedPoint();
        }}
      >
        <label className="text-xs text-muted-foreground">
          x
          <input
            type="number"
            step="any"
            value={entryX}
            onChange={(event) => setEntryX(event.target.value)}
            aria-label={`Point x coordinate, ${gridBounds.x_min} to ${gridBounds.x_max}`}
            className="mt-1 block w-24 rounded-md border border-border bg-background px-2 py-2 text-xs tabular-nums focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          />
        </label>
        <label className="text-xs text-muted-foreground">
          y
          <input
            type="number"
            step="any"
            value={entryY}
            onChange={(event) => setEntryY(event.target.value)}
            aria-label={`Point y coordinate, ${gridBounds.y_min} to ${gridBounds.y_max}`}
            className="mt-1 block w-24 rounded-md border border-border bg-background px-2 py-2 text-xs tabular-nums focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          />
        </label>
        <button type="submit" className="min-h-11 rounded-md border border-border px-3 py-1.5 text-xs font-medium transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
          Add point (class {activeClass})
        </button>
        {entryError && <p role="alert" className="w-full text-[11px] text-destructive">{entryError}</p>}
      </form>
      <div className="md:hidden">
        <button
          type="button"
          onClick={() => setEraseMode((v) => !v)}
          aria-pressed={eraseMode}
          className={`w-full px-3 py-2 rounded-md border text-xs font-medium transition-colors duration-150 min-h-[44px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${
            eraseMode ? "bg-primary text-primary-foreground border-primary" : "border-border text-foreground"
          }`}
        >
          {eraseMode ? "Erasing — tap a point to remove" : "Erase mode"}
        </button>
      </div>
      <canvas
        ref={canvasRef}
        width={width}
        height={height}
        role="img"
        aria-label={`Drawn points editor, ${points.length} points placed. Use the coordinate inputs for keyboard entry.`}
        className="rounded-lg border border-border cursor-crosshair max-w-full h-auto touch-none"
        onClick={handleClick}
        onContextMenu={handleContextMenu}
        onTouchStart={(e) => {
          if (e.touches.length === 1) {
            const t = e.touches[0];
            addOrRemoveAt(t.clientX, t.clientY, eraseMode);
          }
        }}
      />
      <div className="text-[10px] text-muted-foreground text-center">
        <span className="hidden md:inline">Left-click to add points, right-click to remove, Undo restores</span>
        <span className="md:hidden">Tap to add points{eraseMode ? " — tap a point to remove" : " — use Erase mode to remove"}</span>
      </div>
    </div>
  );
}
