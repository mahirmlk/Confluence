import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const read = (path) => readFile(resolve(here, path), "utf8");

test("docs route indexes shipped surfaces, registry labs and the legacy API honestly", async () => {
  const [page, apiDoc] = await Promise.all([
    read("../../src/app/docs/page.tsx"),
    read("../../../docs/API.md"),
  ]);

  // Labs index is generated from the registry, not hand-copied.
  assert.match(page, /LAB_MODULES/u);
  // Start-here destinations are real in-app routes.
  for (const href of ["/app", "/labs", "/learn", "/datasets", "/workspace", "/evals", "/research/attention", "/research/resnet", "/research/lora", "/research/flash-attention", "/research/ddpm", "/research/dpo", "/research/moe", "/research/flow-matching", "/labs/copilot", "/labs/retrieval/ingestion", "/paper-trail"]) {
    assert.ok(page.includes(`"${href}"`), `docs page links ${href}`);
  }
  // Legacy API is labeled as a migration bridge, with retirement not claimed.
  assert.match(page, /legacy FastAPI bridge/iu);
  assert.match(page, /has not happened/u);
  assert.doesNotMatch(page, /fetch\(/u);

  // Every endpoint listed on the page exists in docs/API.md.
  const listed = [...page.matchAll(/\["(POST|GET)", "(\/api\/[^"]+)"/gu)].map((m) => `${m[1]} \`${m[2]}\``);
  assert.ok(listed.length >= 20, `expected >=20 endpoints, found ${listed.length}`);
  for (const endpoint of listed) {
    assert.ok(apiDoc.includes(endpoint), `API.md documents ${endpoint}`);
  }
});
