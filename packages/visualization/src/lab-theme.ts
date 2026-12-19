// Semantic ML-lab theme (ML_LAB_DESIGN §5). One palette for every lab
// renderer and export so the homepage Model Atlas language carries into
// quantitative charts without its decorative stationery.

export interface LabTheme {
  dark: boolean;
  page: string;
  panel: string;
  text: string;
  muted: string;
  plot: string;
  rule: string;
  boundary: string;
  focus: string;
  folder: string;
  errorAccent: string;
  notebookAccent: string;
  /** Observed-class ink per class index (stable, never wraps silently). */
  classInk: readonly string[];
  /** Predicted-region field tints per class index. */
  classField: readonly string[];
  /** Low→high sequential ramp for regression surfaces. */
  regressionRamp: readonly string[];
}

const LIGHT_CLASS_INK = [
  "#31688E", // class 0 — diamond (blue)
  "#D9822B", // class 1 — circle (orange)
  "#23836D",
  "#7965A8",
  "#9A5D32",
  "#176B5B",
  "#7A8B99",
  "#5B7A6E",
  "#8A6D3B",
  "#4A5A6E",
] as const;

const LIGHT_CLASS_FIELD = [
  "#E3ECF2",
  "#FAEFE3",
  "#E1F0EB",
  "#ECE9F3",
  "#F3EAE2",
  "#E0F0EA",
  "#EDF2F0",
  "#E6F0EB",
  "#F3EFE4",
  "#E9EEF2",
] as const;

const DARK_CLASS_INK = [
  "#7FB3D9",
  "#F0B26B",
  "#6FC7AC",
  "#B7A8E0",
  "#D9A86B",
  "#7FD1B9",
  "#A9B8B2",
  "#9FC4B2",
  "#D9C08A",
  "#9AB0C8",
] as const;

const DARK_CLASS_FIELD = [
  "#223140",
  "#3D2C1C",
  "#1E332C",
  "#2C2740",
  "#382A1C",
  "#1E332C",
  "#2A3230",
  "#24332C",
  "#38301E",
  "#28323E",
] as const;

export const LAB_REGRESSION_RAMP_LIGHT = ["#EDF2F0", "#BBDDD2", "#5FA88F", "#176B5B"] as const;
export const LAB_REGRESSION_RAMP_DARK = ["#1B211F", "#2E4A42", "#5FA88F", "#9AD9C2"] as const;

export function getLabTheme(dark: boolean): LabTheme {
  return dark
    ? {
        dark: true,
        page: "#161B1A",
        panel: "#1E2422",
        text: "#E9F0EC",
        muted: "#A9B8B2",
        plot: "#1B211F",
        rule: "#39433F",
        boundary: "#E9F0EC",
        focus: "#7FD1B9",
        folder: "#7FB3D9",
        errorAccent: "#F08A80",
        notebookAccent: "#243830",
        classInk: DARK_CLASS_INK,
        classField: DARK_CLASS_FIELD,
        regressionRamp: LAB_REGRESSION_RAMP_DARK,
      }
    : {
        dark: false,
        page: "#F4F6F5",
        panel: "#FFFFFF",
        text: "#182321",
        muted: "#52625E",
        plot: "#FFFFFF",
        rule: "#DDE5E1",
        boundary: "#203A38",
        focus: "#176B5B",
        folder: "#356D9B",
        errorAccent: "#B43F35",
        notebookAccent: "#E0F0EA",
        classInk: LIGHT_CLASS_INK,
        classField: LIGHT_CLASS_FIELD,
        regressionRamp: LAB_REGRESSION_RAMP_LIGHT,
      };
}

/** True when the document is in dark mode (browser only; defaults to light). */
export function isDarkMode(): boolean {
  return typeof document !== "undefined" && document.documentElement.classList.contains("dark");
}

export function hexToRgb(hex: string): [number, number, number] {
  return [
    Number.parseInt(hex.slice(1, 3), 16),
    Number.parseInt(hex.slice(3, 5), 16),
    Number.parseInt(hex.slice(5, 7), 16),
  ];
}

export function rgbToCss([r, g, b]: [number, number, number], alpha = 1): string {
  return alpha >= 1 ? `rgb(${r},${g},${b})` : `rgba(${r},${g},${b},${alpha})`;
}

/** Observed-class ink. Index is used verbatim; palettes cover 10 classes. */
export function labClassInk(index: number, dark = false): string {
  const palette = dark ? DARK_CLASS_INK : LIGHT_CLASS_INK;
  const safe = Math.max(0, Math.floor(index));
  return palette[safe] ?? palette[safe % palette.length];
}

/** Predicted-region field tint for a class index. */
export function labClassField(index: number, dark = false): string {
  const palette = dark ? DARK_CLASS_FIELD : LIGHT_CLASS_FIELD;
  const safe = Math.max(0, Math.floor(index));
  return palette[safe] ?? palette[safe % palette.length];
}

export function labClassRgb(index: number, dark = false): [number, number, number] {
  return hexToRgb(labClassInk(index, dark));
}

export function labFieldRgb(index: number, dark = false): [number, number, number] {
  return hexToRgb(labClassField(index, dark));
}

/** Distinct marker shapes cycled independently of colour so classes remain
 * separable in greyscale and under colour-vision deficiency. */
export type LabMarkerShape = "diamond" | "circle" | "square" | "triangle" | "cross" | "pentagon" | "hexagon";

const SHAPES: readonly LabMarkerShape[] = ["diamond", "circle", "square", "triangle", "cross", "pentagon", "hexagon"];

export function labShapeForClass(index: number): LabMarkerShape {
  const safe = Math.max(0, Math.floor(index));
  return SHAPES[safe % SHAPES.length];
}

/** Trace a marker path centred at (x, y) with circum-radius r. */
export function traceLabMarker(
  ctx: CanvasRenderingContext2D,
  shape: LabMarkerShape,
  x: number,
  y: number,
  r: number,
): void {
  ctx.beginPath();
  if (shape === "circle") {
    ctx.arc(x, y, r, 0, Math.PI * 2);
    return;
  }
  if (shape === "cross") {
    const t = r * 0.38;
    ctx.moveTo(x - r, y - t);
    ctx.lineTo(x - t, y - t);
    ctx.lineTo(x - t, y - r);
    ctx.lineTo(x + t, y - r);
    ctx.lineTo(x + t, y - t);
    ctx.lineTo(x + r, y - t);
    ctx.lineTo(x + r, y + t);
    ctx.lineTo(x + t, y + t);
    ctx.lineTo(x + t, y + r);
    ctx.lineTo(x - t, y + r);
    ctx.lineTo(x - t, y + t);
    ctx.lineTo(x - r, y + t);
    ctx.closePath();
    return;
  }
  const sides = shape === "diamond" ? 4 : shape === "square" ? 4 : shape === "triangle" ? 3 : shape === "pentagon" ? 5 : 6;
  const rotation = shape === "diamond" ? 0 : shape === "square" ? Math.PI / 4 : -Math.PI / 2;
  for (let i = 0; i < sides; i += 1) {
    const angle = rotation + (i * Math.PI * 2) / sides;
    const px = x + Math.cos(angle) * r;
    const py = y + Math.sin(angle) * r;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
}

/** Interpolate the sequential regression ramp at value in [0, 1]. */
export function labRegressionRgb(value: number, dark = false): [number, number, number] {
  const ramp = (dark ? LAB_REGRESSION_RAMP_DARK : LAB_REGRESSION_RAMP_LIGHT).map(hexToRgb);
  const clamped = Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0));
  const scaled = clamped * (ramp.length - 1);
  const lower = Math.floor(scaled);
  const upper = Math.min(ramp.length - 1, lower + 1);
  const fraction = scaled - lower;
  return ramp[lower].map((channel, i) => Math.round(channel + (ramp[upper][i] - channel) * fraction)) as [number, number, number];
}

/** Binary probability surface: blend predicted-class fields by probability. */
export function labProbabilityRgb(probability: number, dark = false): [number, number, number] {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(probability) ? probability : 0.5));
  const field0 = labFieldRgb(0, dark);
  const field1 = labFieldRgb(1, dark);
  return field0.map((channel, i) => Math.round(channel + (field1[i] - channel) * clamped)) as [number, number, number];
}
