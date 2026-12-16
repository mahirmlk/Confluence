"use strict";

const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");

const source = path.resolve(__dirname, "../classical-ml-workspace-validator.cjs");
const artifact = path.resolve(__dirname, "../../../frontend/public/workers/classical-ml-workspace-validator.js");
const serviceWorker = path.resolve(__dirname, "../../../frontend/public/runtime-cache-sw.js");
const sourceContents = fs.readFileSync(source);
const validatorHash = crypto.createHash("sha256").update(sourceContents).digest("hex");
fs.writeFileSync(artifact, sourceContents);

const serviceWorkerContents = fs.readFileSync(serviceWorker, "utf8");
const versionedServiceWorker = serviceWorkerContents.replace(
  /const VALIDATOR_CACHE_VERSION = "(?:[a-f0-9]+|pending)";/u,
  `const VALIDATOR_CACHE_VERSION = "${validatorHash}";`,
);
if (versionedServiceWorker === serviceWorkerContents && !serviceWorkerContents.includes(`const VALIDATOR_CACHE_VERSION = "${validatorHash}";`)) {
  throw new Error("The runtime cache service worker is missing its validator cache version marker.");
}
if (versionedServiceWorker !== serviceWorkerContents) fs.writeFileSync(serviceWorker, versionedServiceWorker);
