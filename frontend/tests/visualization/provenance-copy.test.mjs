import test from "node:test";
import assert from "node:assert/strict";
import { describeApiCacheStatus, describeApiResultMode } from "../../src/lib/visualization/provenance-copy.mjs";

test("cached API responses are not described as saved-run replays", () => {
  const description = describeApiCacheStatus(true);
  assert.match(description, /cache: hit/);
  assert.match(description, /not a saved-run replay/);
  assert.match(description, /does not establish when/);
});

test("cache miss is reported without inventing an execution timestamp or run ID", () => {
  const description = describeApiCacheStatus(false);
  assert.match(description, /cache: miss/);
  assert.match(description, /no run ID or execution timestamp/);
});

test("missing cache status is explicit", () => {
  assert.match(describeApiCacheStatus(null), /unavailable in this response/);
});

test("API result mode distinguishes a miss, cache hit, and unknown status", () => {
  assert.match(describeApiResultMode(false), /^API result.*cache miss reported$/);
  assert.match(describeApiResultMode(true), /cache hit.*execution time is unavailable/);
  assert.match(describeApiResultMode(null), /execution\/cache mode unavailable/);
});
