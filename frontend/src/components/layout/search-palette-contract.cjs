/* eslint @typescript-eslint/no-require-imports: off */
"use strict";

const { LAB_MODULES } = require("../../lib/compute/lab-registry.cjs");

const STATIC_PAGES = [
  { label: "Home", href: "/", hint: "Page" },
  { label: "Interactive labs", href: "/labs", hint: "Page" },
  { label: "Launch ML visualizer", href: "/app", hint: "Tool" },
  { label: "Algorithm encyclopedia", href: "/algorithms", hint: "Page" },
  { label: "Learning resources", href: "/resources", hint: "Page" },
  { label: "Dataset Studio", href: "/datasets", hint: "Tool" },
  { label: "Grounded Copilot", href: "/labs/copilot", hint: "Tool" },
  { label: "Your documents (RAG ingestion)", href: "/labs/retrieval/ingestion", hint: "Tool" },
  { label: "Workspace", href: "/workspace", hint: "Tool" },
  { label: "Evaluation Studio", href: "/evals", hint: "Tool" },
  { label: "Documentation", href: "/docs", hint: "Page" },
  { label: "Learn foundations", href: "/learn", hint: "Page" },
  { label: "Attention paper", href: "/research/attention", hint: "Research" },
  { label: "ResNet paper", href: "/research/resnet", hint: "Research" },
  { label: "LoRA paper", href: "/research/lora", hint: "Research" },
  { label: "FlashAttention paper", href: "/research/flash-attention", hint: "Research" },
  { label: "DDPM paper", href: "/research/ddpm", hint: "Research" },
  { label: "DPO paper", href: "/research/dpo", hint: "Research" },
  { label: "Mixture of Experts paper", href: "/research/moe", hint: "Research" },
  { label: "Flow Matching paper", href: "/research/flow-matching", hint: "Research" },
];

const PALETTE_PAGES = Object.freeze([
  ...STATIC_PAGES,
  ...LAB_MODULES.map((lab) => ({ label: lab.title, href: lab.href, hint: "Lab" })),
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
