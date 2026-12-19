const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (rel) => fs.readFileSync(path.join(root, rel), "utf8");

test("CI runs the tracked-file secret scan", () => {
  const script = read("scripts/scan-secrets.mjs");
  assert.match(script, /PRIVATE KEY/u);
  assert.match(script, /AKIA/u);
  assert.match(script, /ls-files/u);
  const ci = read(".github/workflows/ci.yml");
  assert.match(ci, /Secret scan/u);
  assert.match(ci, /scan-secrets\.mjs/u);
});

test("secret scan passes on the current tracked tree", () => {
  const out = execFileSync("node", [path.join(root, "scripts/scan-secrets.mjs")], {
    cwd: root,
    encoding: "utf8",
    env: { ...process.env, GIT_CONFIG_COUNT: "1", GIT_CONFIG_KEY_0: "safe.directory", GIT_CONFIG_VALUE_0: root },
  });
  assert.match(out, /secret-scan: clean/u);
});
