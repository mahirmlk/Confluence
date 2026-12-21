const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const Module = require("node:module");
const { spawnSync } = require("node:child_process");
const ts = require("typescript");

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
const { WORKBOOK } = loadTs("src/components/curriculum/lab-workbook.ts");

test("every Lab Bench lesson has workbook problems, questions and a scratch build", () => {
  assert.deepEqual(new Set(Object.keys(WORKBOOK)), new Set(lessons.map((l) => l.id)));
  for (const [id, entry] of Object.entries(WORKBOOK)) {
    assert.ok(entry.scratchTitle && entry.scratchIntro.length > 40, `${id}: scratch intro`);
    assert.ok(entry.scratchSteps.length >= 3, `${id}: scratch steps`);
    assert.equal(entry.problems.length, 4, `${id}: four problems`);
    assert.equal(entry.questions.length, 2, `${id}: two questions`);
    for (const item of [...entry.problems, ...entry.questions]) {
      assert.ok(item.prompt.length > 20 && item.hint && item.solution.length > 20, `${id}: item completeness`);
    }
  }
});

test("every scratch program runs and prints its stated output", () => {
  for (const [id, entry] of Object.entries(WORKBOOK)) {
    const run = spawnSync("python", ["-c", entry.scratchPython], { encoding: "utf8" });
    assert.equal(run.status, 0, `${id}: ${run.stderr}`);
    assert.equal(run.stdout.replace(/\r\n/g, "\n").trim(), entry.scratchExpected.replace(/\r\n/g, "\n").trim(), `${id}: stdout`);
  }
});
