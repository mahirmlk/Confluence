const REQUIRED_TEXT = [
  "id",
  "title",
  "version",
  "reviewedOn",
  "context.problem",
  "context.whyItMatters",
  "context.whenUsed",
  "context.example",
  "intuition.story",
  "experiment.presetLabel",
  "experiment.predictionPrompt",
  "experiment.presetDescription",
  "steps.kind",
  "steps.description",
  "math.equation",
  "math.numericExample",
  "math.derivation",
  "evidence.observation",
  "evidence.limitations",
  "inspection.description",
  "challenge.prompt",
  "challenge.contrastingPresetLabel",
  "challenge.contrastingPresetDescription",
  "challenge.resetLabel",
  "references.methodology",
];

const isRecord = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const hasText = (value) => typeof value === "string" && value.trim().length > 0;

function readPath(value, path) {
  return path.split(".").reduce((current, key) => (isRecord(current) ? current[key] : undefined), value);
}

/** Return every contract problem so content omissions are actionable in one pass. */
function validateLessonManifest(manifest, { viewIds = [] } = {}) {
  const issues = [];
  if (!isRecord(manifest)) return ["manifest: expected an object"];

  for (const path of REQUIRED_TEXT) {
    const value = readPath(manifest, path);
    if (!hasText(value)) issues.push(`${path}: required non-empty text`);
  }

  for (const path of ["intuition.inputs", "intuition.outputs", "intuition.visualEncoding", "steps.items", "math.symbols", "evidence.metrics", "challenge.actions", "references.sources", "links"]) {
    const value = readPath(manifest, path);
    if (!Array.isArray(value) || value.length === 0) issues.push(`${path}: expected at least one authored entry`);
  }

  const steps = manifest.steps?.items;
  if (Array.isArray(steps)) steps.forEach((step, index) => {
    if (!isRecord(step) || !hasText(step.title) || !hasText(step.evidence)) issues.push(`steps.items[${index}]: title and evidence are required`);
    if (step?.view && viewIds.length > 0 && !viewIds.includes(step.view)) issues.push(`steps.items[${index}].view: unknown view #${step.view}`);
  });

  for (const [key, collection] of [["intuition.inputs", manifest.intuition?.inputs], ["intuition.outputs", manifest.intuition?.outputs], ["intuition.visualEncoding", manifest.intuition?.visualEncoding], ["math.symbols", manifest.math?.symbols], ["evidence.metrics", manifest.evidence?.metrics], ["challenge.actions", manifest.challenge?.actions], ["references.sources", manifest.references?.sources], ["links", manifest.links]]) {
    if (!Array.isArray(collection)) continue;
    collection.forEach((entry, index) => {
      const label = entry?.label ?? entry?.name ?? entry?.title;
      const detail = entry?.description ?? entry?.meaning ?? entry?.url ?? entry?.view;
      if (!isRecord(entry) || !hasText(label) || !hasText(detail)) issues.push(`${key}[${index}]: label and explanatory text are required`);
      if (key === "links" && entry?.view && viewIds.length > 0 && !viewIds.includes(entry.view)) issues.push(`links[${index}].view: unknown view #${entry.view}`);
      if (key === "links" && !hasText(entry?.view)) issues.push(`${key}[${index}].view: required rendered view identifier`);
      if (key === "references.sources" && !hasText(entry?.url)) issues.push(`${key}[${index}].url: required source URL`);
      if (key === "references.sources" && entry?.url && !/^https:\/\//.test(entry.url)) issues.push(`references.sources[${index}].url: expected an https URL`);
    });
  }

  if (manifest.steps && !["temporal", "linked-static"].includes(manifest.steps.kind)) issues.push("steps.kind: expected temporal or linked-static");
  if (manifest.experiment && !manifest.experiment.preset?.id) issues.push("experiment.preset.id: required identifier for a working default preset");
  if (manifest.experiment && !manifest.experiment.preset?.target) issues.push("experiment.preset.target: required control target");
  if (manifest.experiment?.preset?.target && viewIds.length > 0 && !viewIds.includes(manifest.experiment.preset.target)) issues.push(`experiment.preset.target: unknown view #${manifest.experiment.preset.target}`);
  if (manifest.experiment?.preset?.values && (!isRecord(manifest.experiment.preset.values) || Object.keys(manifest.experiment.preset.values).length === 0)) issues.push("experiment.preset.values: expected non-empty control values");
  if (manifest.challenge && !manifest.challenge.contrastingPreset?.id) issues.push("challenge.contrastingPreset.id: required identifier");
  if (manifest.challenge && !manifest.challenge.contrastingPreset?.target) issues.push("challenge.contrastingPreset.target: required control target");
  if (manifest.challenge?.contrastingPreset?.target && viewIds.length > 0 && !viewIds.includes(manifest.challenge.contrastingPreset.target)) issues.push(`challenge.contrastingPreset.target: unknown view #${manifest.challenge.contrastingPreset.target}`);
  if (manifest.challenge?.contrastingPreset?.values && (!isRecord(manifest.challenge.contrastingPreset.values) || Object.keys(manifest.challenge.contrastingPreset.values).length === 0)) issues.push("challenge.contrastingPreset.values: expected non-empty control values");
  if (manifest.evidence && !hasText(manifest.evidence.provenance)) issues.push("evidence.provenance: required provenance semantics");
  if (manifest.references && !hasText(manifest.references.reviewNote)) issues.push("references.reviewNote: required content review note");
  if (manifest.reviewedOn && !/^\d{4}-\d{2}-\d{2}$/.test(manifest.reviewedOn)) issues.push("reviewedOn: expected an ISO date (YYYY-MM-DD)");
  if (manifest.version && !/^\d+\.\d+\.\d+$/.test(manifest.version)) issues.push("version: expected a semantic content version (x.y.z)");

  return issues;
}

module.exports = { validateLessonManifest };
