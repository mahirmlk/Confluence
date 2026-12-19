const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const source = (fs.readFileSync(path.join(__dirname, "../src/components/lab/ExperimentView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabShell.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/CompareView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/NotebookView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/SetupFolder.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabSession.tsx"), "utf8"));

test("Learn mode offers guided steps and a prediction answer from current held-out metrics", () => {
  assert.match(source, /Guided experiment steps/);
  assert.match(source, /learnAccuracyAnswer = family === "classification" && classMetrics && Number\.isFinite\(classMetrics\.accuracy\)/);
  assert.match(source, /classMetrics\.accuracy >= 0 && classMetrics\.accuracy <= 1/);
  assert.match(source, /accuracy, the share classified correctly in the examples kept out of model fitting, is \{\(learnAccuracyAnswer \* 100\)\.toFixed\(1\)\}%/);
  assert.match(source, /classMetrics\.accuracy/);
  assert.match(source, /Answer unavailable until current classification metrics finish/);
  assert.match(source, /Accuracy can hide poor results for a less common class/);
  assert.match(source, /Examples excluded from model fitting and used afterward to evaluate predictions/);
  assert.match(source, /Correct predictions divided by all evaluated examples/);
  assert.match(source, /Of the examples predicted as a class, the share that truly belong to that class/);
  assert.match(source, /Of the examples that truly belong to a class, the share the model finds/);
  assert.match(source, /accuracy on examples kept out of model fitting/);
});