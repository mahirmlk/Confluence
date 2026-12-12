import React from "react";
import Link from "next/link";
import { Reveal } from "./Reveal";

const PAPERS = [
  { title: "Attention Is All You Need", citation: "Vaswani et al. · arXiv:1706.03762", href: "/research/attention", lab: "Transformer microscope" },
  { title: "Deep Residual Learning", citation: "He et al. · arXiv:1512.03385", href: "/research/resnet", lab: "Vision lab" },
  { title: "LoRA: Low-Rank Adaptation", citation: "Hu et al. · arXiv:2106.09685", href: "/research/lora", lab: "Neural lab" },
  { title: "FlashAttention", citation: "Dao et al. · arXiv:2205.14135", href: "/research/flash-attention", lab: "Inference efficiency" },
  { title: "Denoising Diffusion Models", citation: "Ho et al. · arXiv:2005.11401", href: "/research/ddpm", lab: "Generative lab" },
  { title: "Direct Preference Optimization", citation: "Rafailov et al. · arXiv:2305.18290", href: "/research/dpo", lab: "Transformer lab" },
  { title: "Switch Transformers (MoE)", citation: "Fedus et al. · arXiv:2101.03961", href: "/research/moe", lab: "Transformer lab" },
  { title: "Flow Matching", citation: "Lipman et al. · arXiv:2210.02747", href: "/research/flow-matching", lab: "Generative lab" },
];

const READING_LIST = [
  {
    title: "Understanding Logistic Regression",
    tag: "Machine Learning",
    href: "/algorithms#algo-logistic-regression",
  },
  {
    title: "Decision Trees from first principles",
    tag: "Machine Learning",
    href: "/algorithms#algo-decision-tree",
  },
  {
    title: "ROC-AUC, without the confusion",
    tag: "Model Evaluation",
    href: "/app",
  },
  {
    title: "The full learning roadmap",
    tag: "All topics",
    href: "/resources",
  },
];

export function Resources() {
  return (
    <section
      id="resources"
      aria-labelledby="resources-heading"
      className="scroll-reveal border-t border-border bg-white"
    >
      <div className="page-shell py-16 max-md:py-16 md:py-24">
        <Reveal>
          <h2 id="resources-heading" className="section-title mt-5 max-w-3xl">
            Papers, taught by computation.
          </h2>
          <p className="font-ui mt-5 max-w-2xl text-[1.05rem] leading-relaxed text-muted-foreground">
            Eight primary papers, each with a live demonstration computed on this site and an explicit statement of what was not replicated. Start from the idea; finish at the experiment it links to.
          </p>
        </Reveal>

        <div className="mt-12 grid gap-12 lg:grid-cols-[1.3fr_0.7fr] lg:gap-20">
          <div>
            <ul>
              {PAPERS.map((paper, i) => (
                <Reveal key={paper.href} delay={Math.min(i * 50, 300)}>
                  <li className={i === PAPERS.length - 1 ? "border-b border-border" : ""}>
                    <Link
                      href={paper.href}
                      className="group grid grid-cols-[44px_1fr_auto] items-center gap-4 border-t border-border py-5 transition-colors duration-150 hover:bg-surface focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-foreground"
                    >
                      <span aria-hidden="true" className="font-mono pl-1 text-[13px] tabular-nums text-muted-foreground">
                        {String(i + 1).padStart(2, "0")}
                      </span>
                      <span className="min-w-0">
                        <span className="font-ui block truncate text-[1.15rem] font-semibold tracking-[-0.02em] text-foreground">
                          {paper.title}
                        </span>
                        <span className="mt-0.5 block truncate text-sm text-muted-foreground">
                          {paper.citation} · lab: {paper.lab}
                        </span>
                      </span>
                      <span aria-hidden="true" className="row-arrow pr-1 text-foreground transition-transform duration-150 group-hover:translate-x-0.5">
                        →
                      </span>
                    </Link>
                  </li>
                </Reveal>
              ))}
            </ul>
          </div>

          <div>
            <h3 className="text-base font-semibold">Reading list</h3>
            <ul className="mt-4">
              {READING_LIST.map((r, i) => (
                <Reveal key={r.title} delay={Math.min(i * 60, 180)}>
                  <li className={i === READING_LIST.length - 1 ? "border-b border-border" : ""}>
                    <Link
                      href={r.href}
                      className="group flex items-center justify-between gap-6 border-t border-border py-5 transition-colors duration-150 hover:bg-surface focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-foreground"
                    >
                      <span className="min-w-0">
                        <span className="block text-xs text-muted-foreground">
                          {r.tag}
                        </span>
                        <span className="font-ui mt-1 block text-[1.1rem] font-semibold tracking-[-0.02em] text-foreground">
                          {r.title}
                        </span>
                      </span>
                      <span aria-hidden="true" className="row-arrow shrink-0 pr-1 text-lg text-foreground transition-transform duration-150 group-hover:translate-x-0.5">
                        →
                      </span>
                    </Link>
                  </li>
                </Reveal>
              ))}
            </ul>
            <p className="mt-5 text-sm leading-6 text-muted-foreground">
              Guided paths over these papers and labs live on the{" "}
              <Link href="/learn" className="font-medium text-foreground underline decoration-border-strong underline-offset-4 hover:decoration-foreground">
                Learn page
              </Link>
              , with local progress and graded challenges.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
