"use strict";

/**
 * Run every frontend `test:*` package script sequentially and
 * report a consolidated pass/fail summary. Used by CI
 * (frontend job) so the node suites cannot silently drift the
 * way they did before the consolidated pre-ship gate.
 * Excluded: test:all itself (the runner) to avoid recursion.
 */

const { spawnSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

const root = path.resolve(__dirname, "..");
const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
const names = Object.keys(pkg.scripts).filter((name) => name.startsWith("test:") && name !== "test:all").sort();

for (const name of names) {
  if (!/^[a-zA-Z0-9:_-]+$/u.test(name)) throw new Error(`Refusing to run suspicious test script name: ${name}`);
}

// Spawn npm through Node directly instead of a shell (avoids DEP0190 arg
// concatenation); fall back to the platform npm shim only if npm-cli.js
// is not present next to the running Node binary.
const npmCli = path.join(path.dirname(process.execPath), "node_modules", "npm", "bin", "npm-cli.js");
const useNodeCli = fs.existsSync(npmCli);
const npmCommand = useNodeCli ? process.execPath : (process.platform === "win32" ? "npm.cmd" : "npm");
const failures = [];
const started = Date.now();
for (const [index, name] of names.entries()) {
  const result = spawnSync(npmCommand, useNodeCli ? [npmCli, "run", name] : ["run", name], {
    cwd: root,
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
    shell: !useNodeCli && process.platform === "win32",
  });
  const ok = result.status === 0;
  if (!ok) {
    failures.push(name);
    const tail = `${result.stdout ?? ""}\n${result.stderr ?? ""}`.split("\n").slice(-50).join("\n");
    console.log(`--- failure output (${name}, last 50 lines) ---\n${tail}\n--- end failure output ---`);
  }
  console.log(`${ok ? "PASS" : "FAIL"} [${index + 1}/${names.length}] ${name}`);
}
const seconds = Math.round((Date.now() - started) / 1000);
console.log(`\n${names.length - failures.length}/${names.length} frontend test scripts passed in ${seconds}s`);
if (failures.length > 0) {
  console.log(`Failing: ${failures.join(", ")}`);
  process.exit(1);
}
