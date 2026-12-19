export const PAPERS = [
  {
    slug: "attention", title: "Attention Is All You Need", year: "2017", authors: "Vaswani et al.", field: "Language models",
    concept: "Scaled attention", question: "How can one token use information from another?",
    experiment: "Change the prompt and inspect the causal attention weights for each head.",
    boundary: "The transformer has fixed teaching weights. It does not reproduce translation results.",
    equation: "softmax(QKᵀ / √dₖ) V", href: "/research/attention", source: "https://arxiv.org/abs/1706.03762",
  },
  {
    slug: "resnet", title: "Deep Residual Learning", year: "2015", authors: "He et al.", field: "Computer vision",
    concept: "Residual connections", question: "Why can a deeper network become harder to train?",
    experiment: "Vary depth and branch Jacobian to compare plain and residual gradient factors.",
    boundary: "The scalar gradient model is illustrative. No image classifier is trained here.",
    equation: "y = F(x) + x", href: "/research/resnet", source: "https://arxiv.org/abs/1512.03385",
  },
  {
    slug: "lora", title: "LoRA: Low-Rank Adaptation", year: "2021", authors: "Hu et al.", field: "Model adaptation",
    concept: "Low-rank updates", question: "How many weights must change to adapt a large model?",
    experiment: "Change projection width and rank, then compare trainable parameter counts.",
    boundary: "The matrix example is exact. It does not fine-tune a pretrained model.",
    equation: "W′ = W + (α/r) BA", href: "/research/lora", source: "https://arxiv.org/abs/2106.09685",
  },
  {
    slug: "flash-attention", title: "FlashAttention", year: "2022", authors: "Dao et al.", field: "Inference systems",
    concept: "Tiled attention", question: "Where does attention spend memory traffic?",
    experiment: "Change sequence length and tile budget to inspect the memory model.",
    boundary: "The counters evaluate formulas. They are not measured GPU timings.",
    equation: "online softmax + tiling", href: "/research/flash-attention", source: "https://arxiv.org/abs/2205.14135",
  },
  {
    slug: "ddpm", title: "Denoising Diffusion Models", year: "2020", authors: "Ho et al.", field: "Generative models",
    concept: "Forward noising", question: "What remains of a sample after many noise steps?",
    experiment: "Move through the noise schedule and inspect signal, noise and posterior mean.",
    boundary: "The forward calculation is analytic. No denoising network runs here.",
    equation: "xₜ = √ᾱₜ x₀ + √(1−ᾱₜ) ε", href: "/research/ddpm", source: "https://arxiv.org/abs/2006.11239",
  },
  {
    slug: "dpo", title: "Direct Preference Optimization", year: "2023", authors: "Rafailov et al.", field: "Language model alignment",
    concept: "Preference pairs", question: "How can a preference pair update a policy directly?",
    experiment: "Change policy and reference log probabilities and read the exact loss.",
    boundary: "The objective is computed for one pair. No policy is trained.",
    equation: "−log σ(βΔ)", href: "/research/dpo", source: "https://arxiv.org/abs/2305.18290",
  },
  {
    slug: "moe", title: "Switch Transformers", year: "2021", authors: "Fedus et al.", field: "Model architecture",
    concept: "Expert routing", question: "What happens when every token chooses one expert?",
    experiment: "Move router logits and watch top-1 choice and batch balance loss.",
    boundary: "Routing is calculated. Expert networks and distributed training are not run.",
    equation: "expert = argmax softmax(logits)", href: "/research/moe", source: "https://arxiv.org/abs/2101.03961",
  },
  {
    slug: "flow-matching", title: "Flow Matching", year: "2022", authors: "Lipman et al.", field: "Generative models",
    concept: "Transport paths", question: "How does a velocity field move noise toward data?",
    experiment: "Move particles along a conditional path and compare integration steps.",
    boundary: "The plotted field is analytic. No velocity network is trained.",
    equation: "dx/dt = vₜ(x)", href: "/research/flow-matching", source: "https://arxiv.org/abs/2210.02747",
  },
] as const;

export type PaperSlug = (typeof PAPERS)[number]["slug"];
