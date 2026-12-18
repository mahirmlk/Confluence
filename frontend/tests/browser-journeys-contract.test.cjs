const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("rendered Chrome smoke harness is dependency-free, bounded, and records honest journey scope", () => {
  const harness = read("frontend/scripts/browser-journeys.cjs");
  const pkg = JSON.parse(read("frontend/package.json"));
  const gitignore = read(".gitignore");

  assert.equal(pkg.scripts["browser:journeys"], "node scripts/browser-journeys.cjs");
  assert.match(gitignore, /frontend\/\.browser-evidence\//u);
  assert.match(harness, /Chrome DevTools Protocol/u);
  assert.match(harness, /--headless=new/u);
  assert.match(harness, /127\.0\.0\.1/u);
  assert.match(harness, /Target\.createTarget/u);
  assert.match(harness, /Page\.captureScreenshot/u);
  assert.match(harness, /browser-journeys-report\.json/u);

  for (const route of ["/", "/app", "/labs/neural", "/labs/vision", "/labs/reinforcement", "/labs/generative", "/labs/retrieval", "/labs/agents", "/labs/copilot", "/research/attention", "/learn", "/workspace"]) {
    assert.match(harness, new RegExp(route.replaceAll("/", "\\/"), "u"), `harness visits ${route}`);
  }

  assert.match(harness, /algorithmBefore/u);
  assert.match(harness, /algorithmAfter: algorithmSelect\?\.value/u);
  assert.match(harness, /allSliders\(\)\[2\]/u, "KNN slider falls back to the third Radix slider in the app panel");
  assert.match(harness, /KeyboardEvent\("keydown", \{ key: "ArrowRight"/u);
  assert.match(harness, /wrongPredictionModalVisible/u);
  assert.match(harness, /relevantControls/u);
  assert.match(harness, /Emulation\.setDeviceMetricsOverride/u);
  assert.match(harness, /width: 390/u);

  assert.match(harness, /not Playwright/u);
  assert.match(harness, /J02 neural training poll/u);
  assert.match(harness, /validationAccuracyPercent/u);
  assert.match(harness, /J15 hosted-AI budget exhaustion remains absent/u);
  assert.match(harness, /Dataset redistribution rights were not evaluated/u);
  assert.doesNotMatch(harness, /from "playwright"|from "@playwright\/test"|require\("playwright"\)/u);
});

test("browser evidence output stays ignored and screenshots are not product fixtures", () => {
  const harness = read("frontend/scripts/browser-journeys.cjs");
  assert.match(harness, /CONFLUENCE_BROWSER_EVIDENCE_DIR/u);
  assert.match(harness, /frontendRoot, ".browser-evidence"/u);
  assert.match(harness, /Screenshots are local evidence artifacts; they are not committed/u);
  assert.doesNotMatch(harness, /writeFileSync\(.*\.png.*JSON\.stringify/u);
});
