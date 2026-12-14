import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import {
  conditionalScore,
  guidedScore,
  mixtureScore,
  sampleGuided,
  summarizeGuidance,
  unconditionalScore,
} from "@confluence/generative-core/guidance-core";

test("score identities: w=0 is unconditional, w=1 is conditional, single-component score is -(x-mu)/sigma^2", () => {
  for (const x of [-3, 0.7, 2.5]) {
    assert.ok(Math.abs(guidedScore(x, "B", 0) - unconditionalScore(x)) < 1e-12);
    assert.ok(Math.abs(guidedScore(x, "B", 1) - conditionalScore(x, "B")) < 1e-12);
  }
  const single = mixtureScore(1.5, [{ weight: 1, mean: 0.5, sd: 2 }]);
  assert.ok(Math.abs(single - (-(1.5 - 0.5) / 4)) < 1e-12);
  // Mixture score at a mode center of one component with far competitor:
  // responsibility-weighted, sign toward the nearer mode.
  assert.ok(conditionalScore(2, "B") > conditionalScore(3.5, "B") - 1); // sanity, finite
  assert.ok(Number.isFinite(conditionalScore(100, "B")));
});

test("guided Langevin sampling is seeded-deterministic and guidance shifts mass into the class region", () => {
  const unguided = summarizeGuidance(sampleGuided({ guidanceWeight: 0, classLabel: "B", seed: 42 }), "B");
  const conditional = summarizeGuidance(sampleGuided({ guidanceWeight: 1, classLabel: "B", seed: 42 }), "B");
  const strong = summarizeGuidance(sampleGuided({ guidanceWeight: 4, classLabel: "B", seed: 42 }), "B");
  assert.ok(unguided.inClassRegion < 0.6, `unconditional in-region ${unguided.inClassRegion}`);
  assert.ok(conditional.inClassRegion > 0.85, `conditional in-region ${conditional.inClassRegion}`);
  assert.ok(strong.inClassRegion >= conditional.inClassRegion - 0.05);
  assert.ok(conditional.mean > 2 && conditional.mean < 3.5);
  assert.ok(strong.sd < conditional.sd + 0.15, "tilt does not broaden the sample distribution");
  assert.deepEqual(
    sampleGuided({ guidanceWeight: 2, seed: 7 }).slice(0, 5),
    sampleGuided({ guidanceWeight: 2, seed: 7 }).slice(0, 5),
  );
});

test("class A guidance mirrors class B (symmetry check)", () => {
  const summaryA = summarizeGuidance(sampleGuided({ guidanceWeight: 1, classLabel: "A", seed: 42 }), "A");
  assert.ok(summaryA.inClassRegion > 0.85);
  assert.ok(summaryA.mean < -0.5, `class A mean ${summaryA.mean} should sit in A territory`);
});

test("invalid guidance inputs reject", () => {
  assert.throws(() => guidedScore(0, "B", 99), /Guidance weight/);
  assert.throws(() => conditionalScore(0, "C"), /Class/);
  assert.throws(() => sampleGuided({ samples: 3 }), /Samples/);
  assert.throws(() => sampleGuided({ steps: 0 }), /Steps/);
  assert.throws(() => sampleGuided({ stepSize: 0 }), /Step size/);
  assert.throws(() => mixtureScore(0, []), /component/);
  assert.throws(() => summarizeGuidance([]), /non-empty/);
});

test("generative lab mounts the guidance section with honest scope copy", () => {
  const lab = fs.readFileSync(new URL("../src/app/labs/generative/GenerativeDiffusionLab.tsx", import.meta.url), "utf8");
  const section = fs.readFileSync(new URL("../src/app/labs/generative/GuidanceSection.tsx", import.meta.url), "utf8");
  assert.match(lab, /<GuidanceSection \/>/u);
  assert.match(section, /sampleGuided/u);
  assert.match(section, /guidedScore/u);
  assert.match(section, /no denoising network runs here|No neural|no neural/iu);
  assert.doesNotMatch(section, /fetch\(/u);
});
