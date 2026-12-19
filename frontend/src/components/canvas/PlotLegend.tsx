"use client";

import { labClassInk, labShapeForClass, type LabMarkerShape } from "@confluence/visualization/lab-theme";

/** Text glyphs mirror the canvas marker shapes so the HTML key reads the
 * same in greyscale, print and for colour-vision deficiency (design §5). */
const SHAPE_GLYPHS: Record<LabMarkerShape, string> = {
  diamond: "◆",
  circle: "●",
  square: "■",
  triangle: "▲",
  cross: "✕",
  pentagon: "⬟",
  hexagon: "⬢",
};

export interface PlotLegendEntry {
  label: number;
  name: string;
  count?: number;
}

interface PlotLegendProps {
  entries: PlotLegendEntry[];
  /** Show the decision-boundary sample (binary classification only). */
  showBoundary?: boolean;
  boundaryLabel?: string;
  /** Total plotted samples, disclosed in the caption (design §5). */
  total?: number;
  dark?: boolean;
}

/**
 * Chart key in normal flow above the plot (ML_LAB_DESIGN §5): observed class
 * by shape + ink, predicted class by pale field swatch, boundary as ink.
 */
export function PlotLegend({ entries, showBoundary = false, boundaryLabel = "Decision boundary", total, dark = false }: PlotLegendProps) {
  if (entries.length === 0) return null;
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 px-1 py-1.5 text-xs text-foreground" aria-label="Chart key">
      <span className="font-medium">Key:</span>
      {entries.map((entry) => (
        <span key={entry.label} className="inline-flex items-center gap-1.5">
          <span aria-hidden="true" style={{ color: labClassInk(entry.label, dark), fontSize: 13, lineHeight: 1 }}>
            {SHAPE_GLYPHS[labShapeForClass(entry.label)]}
          </span>
          <span>
            {entry.name}
            {typeof entry.count === "number" ? <span className="text-muted-foreground"> ({entry.count})</span> : null}
          </span>
        </span>
      ))}
      {showBoundary && (
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden="true" className="inline-block h-0.5 w-5 bg-foreground" />
          <span>{boundaryLabel}</span>
        </span>
      )}
      {typeof total === "number" && <span className="text-muted-foreground">{total} plotted samples</span>}
      <span className="sr-only">Observed class is shown by marker shape and colour; background shows predicted class.</span>
    </div>
  );
}
