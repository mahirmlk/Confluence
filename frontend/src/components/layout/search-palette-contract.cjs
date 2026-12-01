"use strict";

const PALETTE_PAGES = Object.freeze([
  { label: "Home", href: "/", hint: "Page" },
  { label: "Launch ML visualizer", href: "/app", hint: "Tool" },
  { label: "Algorithm encyclopedia", href: "/algorithms", hint: "Page" },
  { label: "Reinforcement learning lab", href: "/labs/reinforcement", hint: "Lab" },
  { label: "Learning resources", href: "/resources", hint: "Page" },
  { label: "Dataset Studio", href: "/datasets", hint: "Tool" },
  { label: "Neural network lab", href: "/labs/neural", hint: "Lab" },
  { label: "Logistic regression lab", href: "/labs/ml/logistic-regression", hint: "Lab" },
  { label: "Pipeline engineering and leakage lab", href: "/labs/pipelines", hint: "Lab" },
  { label: "Agent workflow lab", href: "/labs/agents", hint: "Lab" },
  { label: "Agent guardrails lesson", href: "/labs/agents/guardrails", hint: "Lab" },
  { label: "Agent evaluation lab", href: "/labs/agent-evaluation", hint: "Lab" },
  { label: "Computer vision lab", href: "/labs/vision", hint: "Lab" },
  { label: "Analytic diffusion lab", href: "/labs/generative", hint: "Lab" },
  { label: "Retrieval lab", href: "/labs/retrieval", hint: "Lab" },
  { label: "Learn foundations", href: "/learn", hint: "Page" },
  { label: "Vectors and similarity", href: "/labs/foundations/vectors", hint: "Lab" },
  { label: "Transformer microscope", href: "/labs/transformer", hint: "Lab" },
  { label: "Tokenizer and position lab", href: "/labs/tokenizer", hint: "Lab" },
  { label: "Next-token sampling lab", href: "/labs/text-generation", hint: "Lab" },
  { label: "Inference efficiency lab", href: "/labs/inference-efficiency", hint: "Lab" },
  { label: "Forecasting and anomaly lab", href: "/labs/forecasting", hint: "Lab" },
]);

const MAX_RESULTS = 7;

function filterPaletteItems(items, query, limit = MAX_RESULTS) {
  const normalizedQuery = String(query ?? "").trim().toLocaleLowerCase();
  if (!normalizedQuery) return items.slice(0, limit);

  return items
    .filter((item) =>
      [item.label, item.name, item.taxonomyTag, item.family, item.href]
        .filter((value) => typeof value === "string")
        .some((value) => value.toLocaleLowerCase().includes(normalizedQuery)),
    )
    .slice(0, limit);
}

module.exports = { MAX_RESULTS, PALETTE_PAGES, filterPaletteItems };
