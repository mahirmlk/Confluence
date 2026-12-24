/* eslint @typescript-eslint/no-require-imports: off */
"use strict";

const { LAB_MODULES } = require("@confluence/module-registry");

const STATIC_PAGES = [
  { label: "Home", href: "/", hint: "Page" },
  { label: "Interactive labs", href: "/labs", hint: "Page" },
  { label: "Launch ML visualizer", href: "/app", hint: "Tool" },
  // ML-lab destinations under their new names, indexed by every old name so
  // muscle memory keeps working (ML_LAB_DESIGN §1/§4 migration map).
  { label: "ML Lab — Experiment", href: "/app?view=experiment", hint: "Tool", aliases: ["explore", "visualizer", "run a model", "open the ml lab"] },
  { label: "ML Lab — Compare", href: "/app?view=compare", hint: "Tool", aliases: ["compare models", "comparison", "hyperparameter comparison", "algorithm race", "benchmark"] },
  { label: "ML Lab — Notebook", href: "/app?view=notebook", hint: "Tool", aliases: ["save run", "saved runs", "projects", "workspace", "guest runs", "history"] },
  { label: "Model suggestions", href: "/app", hint: "Tool", aliases: ["recommend", "recommendations", "suggest model"] },
  { label: "Training playback", href: "/app", hint: "Tool", aliases: ["train", "playground", "training playground"] },
  { label: "Live training", href: "/app", hint: "Tool", aliases: ["stream", "streaming", "live training"] },
  { label: "Reading view", href: "/app", hint: "Tool", aliases: ["presentation", "audience mode", "learn mode", "explore mode"] },
  { label: "Lab Bench studies", href: "/labs", hint: "Page", aliases: ["study", "guided studies", "exercises", "bench"] },
  { label: "Algorithm encyclopedia", href: "/algorithms", hint: "Page" },
  { label: "Paper trail", href: "/paper-trail", hint: "Page", aliases: ["papers", "research papers", "reading files", "resources"] },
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
  { label: "Batch Normalization paper", href: "/research/batch-norm", hint: "Research" },
  { label: "Adam paper", href: "/research/adam", hint: "Research" },
  { label: "GAN paper", href: "/research/gan", hint: "Research" },
  { label: "VAE paper", href: "/research/vae", hint: "Research" },
  { label: "BERT paper", href: "/research/bert", hint: "Research" },
  { label: "ViT paper", href: "/research/vit", hint: "Research" },
  { label: "CLIP paper", href: "/research/clip", hint: "Research" },
  { label: "PPO paper", href: "/research/ppo", hint: "Research" },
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
      [item.label, item.name, item.taxonomyTag, item.family, item.href, ...(Array.isArray(item.aliases) ? item.aliases : [])]
        .filter((value) => typeof value === "string")
        .some((value) => value.toLocaleLowerCase().includes(normalizedQuery)),
    )
    .slice(0, limit);
}

module.exports = { MAX_RESULTS, PALETTE_PAGES, filterPaletteItems };
