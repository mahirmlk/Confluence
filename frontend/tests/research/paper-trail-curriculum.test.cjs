const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const Module = require("node:module");
const { spawnSync } = require("node:child_process");
const ts = require("typescript");
const katex = require("katex");

function loadTs(relativePath) {
  const file = path.join(__dirname, "../..", relativePath);
  const source = fs.readFileSync(file, "utf8");
  const javascript = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
    fileName: file,
  }).outputText;
  const compiled = new Module(file, module);
  compiled.filename = file;
  compiled.paths = Module._nodeModulePaths(path.dirname(file));
  compiled._compile(javascript, file);
  return compiled.exports;
}

const { PAPERS } = loadTs("src/components/paper-trail/papers.ts");
const { STUDIES } = loadTs("src/components/paper-trail/studies.ts");
const { RESEARCH_NOTES } = loadTs("src/components/paper-trail/research-notes.ts");

test("every Paper Trail article has a source-backed practical study", () => {
  assert.equal(PAPERS.length, 16);
  assert.deepEqual(new Set(Object.keys(STUDIES)), new Set(PAPERS.map((paper) => paper.slug)));
  assert.deepEqual(new Set(Object.keys(RESEARCH_NOTES)), new Set(PAPERS.map((paper) => paper.slug)));
  for (const paper of PAPERS) {
    const study = STUDIES[paper.slug];
    const note = RESEARCH_NOTES[paper.slug];
    assert.ok(study && study.motivation && study.foundations.length >= 3, paper.slug);
    assert.ok(note.title && note.paragraphs.length === 2 && note.paragraphs.join(" ").split(/\s+/).length >= 175, `${paper.slug}: research note`);
    assert.ok(study.derivation.length > 400 && study.symbols.length > 150, `${paper.slug}: derivation`);
    assert.equal(study.protocols.length, 3, `${paper.slug}: experiments`);
    assert.ok(study.algorithm.length >= 3 && study.python && study.complexity, `${paper.slug}: implementation`);
    assert.ok(study.cautions.length >= 3 && study.exercises.length >= 2, `${paper.slug}: limitations and assessment`);
    assert.doesNotThrow(() => katex.renderToString(study.equation, { throwOnError: true }), `${paper.slug}: mathematics`);
    assert.match(paper.source, /^https:\/\/arxiv\.org\/abs\/\d{4}\.\d{4,5}$/);
    const parsed = spawnSync("python", ["-c", "import ast,sys; ast.parse(sys.stdin.read())"], { input: study.python, encoding: "utf8" });
    assert.equal(parsed.status, 0, `${paper.slug}: ${parsed.stderr}`);
  }
});

test("worked landmarks and source IDs remain consistent", () => {
  const approx = (actual, expected, tolerance = 1e-3) => assert.ok(Math.abs(actual - expected) < tolerance, `${actual} != ${expected}`);
  approx(1 / (1 + Math.exp(-1 / Math.sqrt(2))), 0.6698);
  approx(Math.pow(.9, 3), .729);
  approx(2 * 768 * 8 / (768 * 768), .020833, 1e-5);
  assert.equal(2 * 1024 ** 2 * 2 / 1024 ** 2, 4); // two 16-bit arrays, MiB
  approx(Math.sqrt(.25) * 2 + Math.sqrt(.75) * .5, 1.433013);
  approx(Math.log1p(Math.exp(-.2)), .598139);
  assert.equal(Math.ceil(1.25 * 1024 / 4), 320);
  assert.deepEqual([(1 - .4) * 0 + .4 * 2, (1 - .4) * 0 + .4 * -1], [.8, -.4]);
  assert.equal(PAPERS.find((paper) => paper.slug === "ddpm").source, "https://arxiv.org/abs/2006.11239");
  // Landmarks for the eight added reading files.
  // BatchNorm on (2, 4, 4, 6): mean 4, variance 2, first xhat = -2/sqrt(2).
  approx((2 - 4) / Math.sqrt(2), -1.414214, 1e-5);
  // Adam first corrected step with constant gradient keeps magnitude eta.
  approx(0.1 * 2 / Math.sqrt(4), 0.1, 1e-9);
  // GAN equilibrium: every score at one half gives 2*log(1/2).
  approx(2 * Math.log(0.5), -1.386294, 1e-5);
  // VAE KL at mu 0.5, sigma^2 0.25.
  approx(0.5 * (0.25 + 0.25 - 1 - Math.log(0.25)), 0.443147, 1e-5);
  // BERT masked loss for true-token probabilities 0.4, 0.7, 0.2.
  approx(-(Math.log(0.4) + Math.log(0.7) + Math.log(0.2)) / 3, 0.960802, 1e-5);
  // ViT: 224 image, patch 16 gives 14x14 = 196 patches, 197 tokens with class.
  assert.equal((224 / 16) ** 2, 196);
  assert.equal((224 / 16) ** 2 + 1, 197);
  // CLIP: cosines 0.8 and 0.1 at tau 0.5 give match probability near 0.8022.
  approx(Math.exp(1.6) / (Math.exp(1.6) + Math.exp(0.2)), 0.802184, 1e-5);
  // PPO: ratio 1.5, advantage 2, eps 0.2 clips to 1.2, objective 2.4.
  assert.equal(Math.min(1.5 * 2, Math.min(1.2, Math.max(0.8, 1.5)) * 2), 2.4);
  assert.equal(PAPERS.find((paper) => paper.slug === "ppo").source, "https://arxiv.org/abs/1707.06347");
});
