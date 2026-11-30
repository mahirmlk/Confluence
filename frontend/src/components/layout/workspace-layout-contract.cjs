const DEFAULT_SIDEBAR_WIDTH = 320;
const MIN_SIDEBAR_WIDTH = 256;
const MAX_SIDEBAR_WIDTH = 448;
const SIDEBAR_RESIZE_STEP = 16;
const COLLAPSED_SIDEBAR_WIDTH = 64;
const SIDEBAR_RESIZER_WIDTH = 8;

function clampSidebarWidth(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return DEFAULT_SIDEBAR_WIDTH;
  return Math.min(MAX_SIDEBAR_WIDTH, Math.max(MIN_SIDEBAR_WIDTH, Math.round(numeric)));
}

function readSidebarWidth(value) {
  if (typeof value !== "string" || value.trim() === "") return DEFAULT_SIDEBAR_WIDTH;
  const numeric = Number(value);
  return Number.isFinite(numeric) ? clampSidebarWidth(numeric) : DEFAULT_SIDEBAR_WIDTH;
}

function resizeSidebarWidth(currentWidth, key) {
  if (key === "Home") return MIN_SIDEBAR_WIDTH;
  if (key === "End") return MAX_SIDEBAR_WIDTH;
  if (key === "ArrowLeft") return clampSidebarWidth(currentWidth - SIDEBAR_RESIZE_STEP);
  if (key === "ArrowRight") return clampSidebarWidth(currentWidth + SIDEBAR_RESIZE_STEP);
  return null;
}

function chooseCanvasDimension(measured, fallback, minimum = 200) {
  const candidate = Number.isFinite(measured) && measured > 0 ? measured : fallback;
  if (!Number.isFinite(candidate)) return minimum;
  return Math.max(minimum, Math.round(candidate));
}

module.exports = {
  COLLAPSED_SIDEBAR_WIDTH,
  DEFAULT_SIDEBAR_WIDTH,
  MAX_SIDEBAR_WIDTH,
  MIN_SIDEBAR_WIDTH,
  SIDEBAR_RESIZER_WIDTH,
  clampSidebarWidth,
  chooseCanvasDimension,
  readSidebarWidth,
  resizeSidebarWidth,
};
