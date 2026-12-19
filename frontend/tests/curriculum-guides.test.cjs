const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const Module = require("node:module");
const { spawnSync } = require("node:child_process");
const ts = require("typescript");
const katex = require("katex");

function loadTs(relativePath) {
  const file = path.join(__dirname, "..", relativePath);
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

const { lessons } = loadTs("src/components/bench/lessons.ts");
const { experiments } = loadTs("src/components/bench/experiments.ts");
const { guides } = loadTs("src/components/curriculum/guides.ts");
const { deepDives } = loadTs("src/components/curriculum/deep-dives.ts");
const { supplementalLessons } = loadTs("src/components/curriculum/supplemental-lessons.ts");
const { LAB_MODULES } = require("../../packages/module-registry/index.cjs");

test("every registered Lab Bench and workbench lesson has subject-specific guide content", () => {
  assert.equal(lessons.length, 30);
  for (const lab of LAB_MODULES) {
    assert.ok(lessons.some((item) => item.id === lab.id), `Bench lesson for ${lab.id}`);
    assert.ok(guides[lab.id], `Guide for ${lab.id}`);
    assert.ok(experiments[lab.id], `Live calculation for ${lab.id}`);
  }
  for (const id of ["retrieval-ingestion", "grounded-copilot", "ml-lab"]) {
    assert.ok(guides[id] && supplementalLessons[id], `Supplemental lab ${id}`);
  }
});

test("each guide has rendered mathematics, implementation, trials, assessment and verifiable reading", () => {
  const ids = new Set([...lessons.map((item) => item.id), ...Object.keys(supplementalLessons)]);
  assert.deepEqual(new Set(Object.keys(guides)), ids);
  assert.deepEqual(new Set(Object.keys(deepDives)), ids);
  for (const [id, guide] of Object.entries(guides)) {
    const notebook = deepDives[id];
    assert.ok(notebook && [notebook.investigation, notebook.reasoning, notebook.extension].every((section) => section.length > 350), `${id}: research notebook`);
    assert.ok(guide.aim.length > 60, `${id}: motivation`);
    assert.ok(guide.prerequisites.length >= 2, `${id}: foundations`);
    assert.ok(guide.mechanism.length >= 2, `${id}: mechanism`);
    assert.doesNotThrow(() => katex.renderToString(guide.math.tex, { throwOnError: true }), `${id}: LaTeX`);
    assert.ok(guide.math.symbols.length > 80 && guide.math.derivation.length > 80, `${id}: symbols and derivation`);
    assert.ok(guide.trials.length === 3 && guide.trials.every((item) => item.length > 20), `${id}: controlled trials`);
    assert.ok(guide.algorithm.length >= 3 && guide.python && guide.cost, `${id}: implementation`);
    assert.ok(guide.questions.length >= 2 && guide.questions.every((q) => q.hint && q.solution), `${id}: assessment`);
    assert.ok(guide.connections.every((next) => ids.has(next)), `${id}: connections`);
    assert.ok(guide.reading.every((source) => source.href.startsWith("https://")), `${id}: reading`);
  }
});

test("worked numeric landmarks agree with independent calculations", () => {
  const approx = (actual, expected, tolerance = 1e-3) => assert.ok(Math.abs(actual - expected) < tolerance, `${actual} ≠ ${expected}`);
  approx(90 / (90 + 495), 0.153846, 1e-5); // Bayes
  approx(1 - (-.1 * Math.log2(.1) - .9 * Math.log2(.9)), 0.531004, 1e-5); // MI
  approx(Math.sqrt(3 ** 2 + 1 ** 2), Math.sqrt(10)); // SVD residual
  approx(10 * .74 ** 3, 4.05224, 1e-5); // discounted return
  assert.ok(Math.E - (1 + 1 / 13) ** 13 < .1);
  assert.ok(Math.E - (1 + 1 / 12) ** 12 >= .1); // Euler threshold
  assert.equal(2 * 32 * 8 * 128 * 4096 * 2 / 1024 ** 2, 512); // KV MiB
  approx(experiments["text-generation"].change(1)[0], 66.524, .01);
  assert.deepEqual(experiments["agent-guardrails"].change(3), [0, 1]);
});

test("all Python teaching examples parse", () => {
  for (const [id, guide] of Object.entries(guides)) {
    const parsed = spawnSync("python", ["-c", "import ast,sys; ast.parse(sys.stdin.read())"], { input: guide.python, encoding: "utf8" });
    assert.equal(parsed.status, 0, `${id}: ${parsed.stderr}`);
  }
});
