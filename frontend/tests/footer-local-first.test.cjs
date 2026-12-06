const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const footer = fs.readFileSync(path.join(__dirname, "../src/components/layout/Footer.tsx"), "utf8");

test("shared footer does not probe API health or make network requests on local-first routes", () => {
  assert.doesNotMatch(footer, /fetch\(|axios\.|API_URL|sendBeacon|XMLHttpRequest/);
  assert.doesNotMatch(footer, /Checking API health|API reachable|API unavailable/);
  assert.match(footer, /Local compute · supported experiments/);
  assert.match(footer, /Account sync is a separate, explicit action/);
});
