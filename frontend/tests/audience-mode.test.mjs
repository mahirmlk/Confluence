import test from "node:test";
import assert from "node:assert/strict";
import {
  AUDIENCE_MODE_STORAGE_KEY,
  DEFAULT_AUDIENCE_MODE,
  loadAudienceMode,
  parseAudienceMode,
  saveAudienceMode,
} from "@confluence/app-core/audience-mode";

test("audience mode parser accepts only the three documented modes", () => {
  assert.equal(parseAudienceMode("learn"), "learn");
  assert.equal(parseAudienceMode("explore"), "explore");
  assert.equal(parseAudienceMode("research"), "research");
  assert.equal(parseAudienceMode("advanced"), null);
  assert.equal(parseAudienceMode(null), null);
});

test("preference loading uses Explore as a safe fallback for missing or invalid values", () => {
  assert.equal(loadAudienceMode({ getItem: () => null }), DEFAULT_AUDIENCE_MODE);
  assert.equal(loadAudienceMode({ getItem: () => "unknown" }), DEFAULT_AUDIENCE_MODE);
  assert.equal(loadAudienceMode({ getItem: () => { throw new Error("storage disabled"); } }), DEFAULT_AUDIENCE_MODE);
});

test("saving changes only the presentation preference key", () => {
  const entries = new Map([["confluence-run-state", "preserve this"]]);
  const writes = [];
  const storage = {
    getItem(key) { return entries.get(key) ?? null; },
    setItem(key, value) { writes.push([key, value]); entries.set(key, value); },
  };
  assert.equal(saveAudienceMode(storage, "learn"), true);
  assert.deepEqual(writes, [[AUDIENCE_MODE_STORAGE_KEY, "learn"]]);
  assert.equal(entries.get("confluence-run-state"), "preserve this");
  assert.equal(loadAudienceMode(storage), "learn");
  assert.equal(saveAudienceMode(storage, "unexpected"), false);
});

test("storage write failure does not prevent an in-memory mode change", () => {
  assert.equal(saveAudienceMode({ setItem() { throw new Error("quota"); } }, "research"), false);
});
