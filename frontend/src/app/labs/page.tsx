import type { Metadata } from "next";
import Link from "next/link";
import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { LabRouteReadiness } from "@/components/labs/LabRouteReadiness";
import { COMPUTE_LABELS, LAB_MODULES } from "@/lib/compute/lab-registry.cjs";

export const metadata: Metadata = {
  title: "Interactive AI Labs | Confluence",
  description: "Explore implemented, local-first machine learning, neural, language model, retrieval, agent, vision, and reinforcement learning labs.",
};

const categories = [...new Set(LAB_MODULES.map((lab) => lab.category))];

export default function LabsPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main" className="mx-auto w-full max-w-(--nav-max) px-5 pb-24 pt-28 sm:px-8">
        <header className="max-w-3xl">
          <p className="font-ui text-sm font-medium text-muted-foreground">Confluence · Interactive catalog</p>
          <h1 className="mt-3 font-display text-4xl font-semibold leading-[1.05] tracking-[-0.02em] sm:text-5xl">Labs built around measured work</h1>
          <p className="mt-4 max-w-2xl text-base leading-7 text-muted-foreground">
            Open a lab to inspect the computation, its evidence, and its limits. Local execution details below describe the shipped route; they do not imply a pretrained model or a hosted service.
          </p>
        </header>

        <div className="mt-10 space-y-10">
          {categories.map((category) => {
            const labs = LAB_MODULES.filter((lab) => lab.category === category);
            return (
              <section key={category} aria-labelledby={`labs-${category.toLowerCase().replaceAll(" ", "-")}`} className="content-auto scroll-reveal">
                <div className="flex items-center gap-4">
                  <h2 id={`labs-${category.toLowerCase().replaceAll(" ", "-")}`} className="font-display text-xl font-semibold tracking-[-0.01em]">{category}</h2>
                  <span aria-hidden="true" className="h-px flex-1 bg-border" />
                </div>
                <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                  {labs.map((lab) => (
                    <article key={lab.id} className="surface-card flex min-h-52 flex-col rounded-xl p-5 transition-[transform,box-shadow] duration-200 hover:-translate-y-0.5 motion-reduce:transform-none motion-reduce:transition-none">
                      <span className="font-ui text-xs font-medium text-muted-foreground">{COMPUTE_LABELS[lab.compute]}</span>
                      <LabRouteReadiness engine={lab.compute} />
                      <h3 className="mt-3 font-display text-lg font-semibold tracking-[-0.01em]"><Link href={lab.href} className="rounded-sm decoration-foreground/30 underline-offset-4 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">{lab.title}</Link></h3>
                      <p className="mt-2 text-sm leading-6 text-muted-foreground">{lab.description}</p>
                      <p className="mt-3 border-t border-border pt-3 text-xs leading-5 text-muted-foreground">Evidence: {lab.evidence}</p>
                      {lab.learningLink && <Link href={lab.learningLink.href} className="mt-2 self-start text-xs text-primary underline underline-offset-4 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">{lab.learningLink.label}</Link>}
                      {lab.capabilities && <details className="mt-2 rounded-md border border-border bg-surface/70 px-2.5 py-2 text-[10px] leading-5 text-muted-foreground">
                        <summary className="cursor-pointer rounded-sm font-medium text-foreground transition-colors duration-150 hover:text-foreground/80 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">Run details</summary>
                        <dl className="mt-2 space-y-1.5 tabular-nums">
                          <div><dt className="inline font-semibold text-foreground">Modes: </dt><dd className="inline">{lab.capabilities.supportedModes.join(" · ")}</dd></div>
                          <div><dt className="inline font-semibold text-foreground">Default preset: </dt><dd className="inline">{lab.capabilities.defaultPresetId}</dd></div>
                          <div><dt className="inline font-semibold text-foreground">Learning context: </dt><dd className="inline">{lab.capabilities.lessonRoute === lab.href ? "Explanations are integrated into this lab." : <Link href={lab.capabilities.lessonRoute} className="underline underline-offset-2">Open the linked lesson</Link>}</dd></div>
                          <div><dt className="inline font-semibold text-foreground">Browser requirements: </dt><dd className="inline">{lab.capabilities.deviceRequirements.join(" · ")}</dd></div>
                          <div><dt className="inline font-semibold text-foreground">Inputs: </dt><dd className="inline">{lab.capabilities.inputModalities.join("; ")}</dd></div>
                          <div><dt className="inline font-semibold text-foreground">Limits: </dt><dd className="inline break-words font-mono">{JSON.stringify(lab.capabilities.resourceLimits)}</dd></div>
                          <div><dt className="inline font-semibold text-foreground">Presets: </dt><dd className="inline">{lab.capabilities.presets.join(" · ") || "None"}</dd></div>
                          <div><dt className="inline font-semibold text-foreground">Outputs: </dt><dd className="inline">{lab.capabilities.visualArtifacts.join(" · ")}</dd></div>
                          <div><dt className="inline font-semibold text-foreground">Evaluation: </dt><dd className="inline">{lab.capabilities.evaluators.join(" · ") || "No evaluator implemented"}</dd></div>
                          <div><dt className="inline font-semibold text-foreground">Exports: </dt><dd className="inline">{lab.capabilities.exportFormats.join(" · ") || "No export implemented"}</dd></div>
                          <div><dt className="inline font-semibold text-foreground">Compute estimate: </dt><dd className="inline">{lab.capabilities.computeEstimate.kind} budget from declared input limits; wall time and peak memory have not been measured.</dd></div>
                          <div><dt className="inline font-semibold text-foreground">Data: </dt><dd className="inline">{lab.capabilities.dataRevision}</dd></div>
                          <div><dt className="inline font-semibold text-foreground">Model/compute: </dt><dd className="inline">{lab.capabilities.modelRevision}</dd></div>
                        </dl>
                      </details>}
                      <Link href={lab.href} className="mt-auto self-start pt-3 text-xs font-semibold text-foreground/80 underline decoration-foreground/30 underline-offset-4 transition-colors duration-150 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">Open lab</Link>
                    </article>
                  ))}
                </div>
              </section>
            );
          })}
        </div>
      </main>
      <Footer />
    </div>
  );
}
