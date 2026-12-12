const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const {
  DEFAULT_SIDEBAR_WIDTH,
  MAX_SIDEBAR_WIDTH,
  MIN_SIDEBAR_WIDTH,
  clampSidebarWidth,
  chooseCanvasDimension,
  readSidebarWidth,
  resizeSidebarWidth,
} = require("../src/components/layout/workspace-layout-contract.cjs");

test("mobile sidebar toggle exposes expanded state and controlled panel", () => {
  const appPage = readFileSync(resolve(__dirname, "../src/app/app/page.tsx"), "utf8");
  const toggle = appPage.match(/aria-label="Toggle sidebar"[\s\S]{0,180}?aria-expanded=\{sidebarOpen\}[\s\S]{0,100}?aria-controls="app-sidebar-content"/);
  assert.ok(toggle, "mobile sidebar button must announce its open state and controlled panel");
  assert.match(appPage, /id="app-sidebar-content"/, "expanded state must reference an existing panel");
});

test("mobile analysis inspector is a focus-managed non-modal bottom sheet", () => {
  const appPage = readFileSync(resolve(__dirname, "../src/app/app/page.tsx"), "utf8");
  const mobileStyles = readFileSync(resolve(__dirname, "../src/app/mobile.css"), "utf8");

  assert.match(appPage, /id="analysis-inspector"[\s\S]*?role="region"[\s\S]*?aria-labelledby="analysis-inspector-title"/);
  assert.match(appPage, /aria-label="Close analysis inspector"[\s\S]*?max-md:min-w-\[44px\][\s\S]*?max-md:min-h-\[44px\]/);
  assert.match(appPage, /aria-expanded=\{activePanel === "metrics"\}[\s\S]*?aria-controls="analysis-inspector"/);
  assert.match(appPage, /event\.key === "Escape"[\s\S]*?setActivePanel\(null\)/);
  assert.match(appPage, /analysisPanelCloseRef\.current\?\.focus\(\)/);
  assert.match(appPage, /returnTarget\?\.isConnected[\s\S]*?canvasContainerRef\.current\?\.focus\(\)/);
  assert.match(appPage, /aria-label="Dismiss analysis inspector"[\s\S]*?setActivePanel\(null\)/);
  assert.doesNotMatch(appPage, /aria-modal/);
  assert.match(mobileStyles, /\.mobile-analysis-inspector\s*\{[\s\S]*?position:\s*fixed[\s\S]*?max-height:\s*min\(72dvh[\s\S]*?safe-area-inset-bottom[\s\S]*?overscroll-behavior:\s*contain[\s\S]*?transform:\s*translateY\(0\)/);
  assert.match(mobileStyles, /@media\s*\(prefers-reduced-motion:\s*reduce\)[\s\S]*?\.mobile-analysis-inspector[\s\S]*?transition:\s*none/);
});

test("sidebar width restore rejects invalid values and clamps saved widths", () => {
  assert.equal(readSidebarWidth(null), DEFAULT_SIDEBAR_WIDTH);
  assert.equal(readSidebarWidth("not-a-width"), DEFAULT_SIDEBAR_WIDTH);
  assert.equal(readSidebarWidth("220"), MIN_SIDEBAR_WIDTH);
  assert.equal(readSidebarWidth("900"), MAX_SIDEBAR_WIDTH);
  assert.equal(readSidebarWidth("383.4"), 383);
});

test("pointer resizing stays within a readable sidebar width", () => {
  assert.equal(clampSidebarWidth(MIN_SIDEBAR_WIDTH - 1), MIN_SIDEBAR_WIDTH);
  assert.equal(clampSidebarWidth(MAX_SIDEBAR_WIDTH + 1), MAX_SIDEBAR_WIDTH);
  assert.equal(clampSidebarWidth(351.7), 352);
});

test("separator keyboard controls resize and expose Home/End bounds", () => {
  assert.equal(resizeSidebarWidth(320, "ArrowLeft"), 304);
  assert.equal(resizeSidebarWidth(320, "ArrowRight"), 336);
  assert.equal(resizeSidebarWidth(320, "Home"), MIN_SIDEBAR_WIDTH);
  assert.equal(resizeSidebarWidth(320, "End"), MAX_SIDEBAR_WIDTH);
  assert.equal(resizeSidebarWidth(320, "Enter"), null);
});

test("canvas sizing uses measured content space after responsive context panels render", () => {
  assert.equal(chooseCanvasDimension(417.4, 700), 417);
  assert.equal(chooseCanvasDimension(0, 520), 520);
  assert.equal(chooseCanvasDimension(Number.NaN, 150), 200);
});
