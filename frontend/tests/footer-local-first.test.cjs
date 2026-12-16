const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const footer = fs.readFileSync(path.join(__dirname, "../src/components/layout/Footer.tsx"), "utf8");

test("shared footer is a static image with a linked maker credit", () => {
  assert.doesNotMatch(footer, /fetch\(|axios\.|API_URL|sendBeacon|XMLHttpRequest/);
  assert.doesNotMatch(footer, /Checking API health|API reachable|API unavailable/);
  assert.match(footer, /footer-olive-field\.png/);
  assert.match(footer, /built by/);
  assert.match(footer, />Mahir Malik<\/a>/);
  assert.match(footer, /https:\/\/www\.mahirmalik\.in\//);
});
