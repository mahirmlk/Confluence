#!/usr/bin/env node
// High-precision secret scan over git-tracked files.
// Fails (exit 1) on private-key blocks, well-known cloud/token formats,
// or a tracked .env file. Deliberately narrow patterns to avoid false
// positives on documented placeholders and test fixtures.
import { execFileSync } from "node:child_process";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");

const PATTERNS = [
  { name: "private-key", re: /-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----/ },
  { name: "aws-access-key-id", re: /\bAKIA[0-9A-Z]{16}\b/ },
  { name: "github-token", re: /\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b/ },
  { name: "github-fine-grained-token", re: /\bgithub_pat_[A-Za-z0-9_]{30,}\b/ },
  { name: "gitlab-token", re: /\bglpat-[A-Za-z0-9_-]{20,}\b/ },
  { name: "slack-token", re: /\bxox[bpars]-[A-Za-z0-9-]{10,}\b/ },
  { name: "google-api-key", re: /\bAIza[0-9A-Za-z_-]{35}\b/ },
];

const files = execFileSync("git", ["-c", `safe.directory=${repoRoot}`, "ls-files"], { cwd: repoRoot, encoding: "utf8" })
  .split("\n")
  .filter(Boolean)
  .filter((f) => !f.endsWith(".whl") && !f.endsWith(".png") && !f.endsWith(".jpg") && !f.endsWith(".woff2"));

const trackedEnv = files.filter((f) => /(^|\/)\.env$/.test(f));
let hits = 0;
for (const file of trackedEnv) {
  console.error(`secret-scan: tracked env file must not be committed: ${file}`);
  hits++;
}

const { readFileSync } = await import("node:fs");
for (const file of files) {
  let text;
  try {
    text = readFileSync(resolve(repoRoot, file), "utf8");
  } catch {
    continue;
  }
  if (text.includes("\u0000")) continue;
  for (const { name, re } of PATTERNS) {
    if (re.test(text)) {
      console.error(`secret-scan: ${name} pattern found in ${file}`);
      hits++;
    }
  }
}

if (hits > 0) {
  console.error(`secret-scan: FAILED with ${hits} finding(s)`);
  process.exit(1);
}
console.log(`secret-scan: clean (${files.length} tracked files)`);
