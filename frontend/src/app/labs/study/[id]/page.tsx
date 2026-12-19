import { notFound } from "next/navigation";
import Link from "next/link";
import { Navbar } from "@/components/layout/Navbar";
import { Footer } from "@/components/layout/Footer";
import { LAB_MODULES, COMPUTE_LABELS } from "@confluence/module-registry";
import Bench from "@/components/bench/Bench";
import { lessons } from "@/components/bench/lessons";
import { LabRouteReadiness } from "@/components/labs/LabRouteReadiness";
type Props = { params: Promise<{ id: string }> };
export function generateStaticParams() {
  return lessons.map(({ id }) => ({ id }));
}
export async function generateMetadata({ params }: Props) {
  const { id } = await params;
  const lesson = lessons.find((item) => item.id === id);
  return {
    title: lesson ? lesson.title + " | Confluence" : "The lab bench",
    description: lesson?.question,
  };
}
export default async function GuidedLab({ params }: Props) {
  const { id } = await params;
  const lab = LAB_MODULES.find((t) => t.id === id);
  if (!lab || !lessons.some((l) => l.id === id)) notFound();
  return (
    <>
      <Navbar />
      <main id="main">
        <Bench
          selected={id}
          routes={[{ id, title: lab.title, href: lab.href }]}
        />
        <details className="mx-auto w-full max-w-5xl px-6 py-6">
          <summary className="cursor-pointer">
            Full workbench · computation and limits
          </summary>
          <span className="font-ui text-xs font-medium text-muted-foreground">
            {COMPUTE_LABELS[lab.compute]}
          </span>
          <LabRouteReadiness engine={lab.compute} />

          <p className="mt-2 text-sm leading-6 text-muted-foreground">
            {lab.description}
          </p>
          <p className="mt-3 border-t border-border pt-3 text-xs leading-5 text-muted-foreground">
            Evidence: {lab.evidence}
          </p>
          {lab.learningLink && (
            <Link
              href={lab.learningLink.href}
              className="mt-2 self-start text-xs text-primary underline underline-offset-4 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              {lab.learningLink.label}
            </Link>
          )}
          {lab.capabilities && (
            <details className="mt-2 rounded-md border border-border bg-surface/70 px-2.5 py-2 text-[10px] leading-5 text-muted-foreground">
              <summary className="cursor-pointer rounded-sm font-medium text-foreground transition-colors duration-150 hover:text-foreground/80 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
                Run details
              </summary>
              <dl className="mt-2 space-y-1.5 tabular-nums">
                <div>
                  <dt className="inline font-semibold text-foreground">
                    Modes:{" "}
                  </dt>
                  <dd className="inline">
                    {lab.capabilities.supportedModes.join(" · ")}
                  </dd>
                </div>
                <div>
                  <dt className="inline font-semibold text-foreground">
                    Default preset:{" "}
                  </dt>
                  <dd className="inline">{lab.capabilities.defaultPresetId}</dd>
                </div>
                <div>
                  <dt className="inline font-semibold text-foreground">
                    Learning context:{" "}
                  </dt>
                  <dd className="inline">
                    {lab.capabilities.lessonRoute === lab.href ? (
                      "Explanations are integrated into this lab."
                    ) : (
                      <Link
                        href={lab.capabilities.lessonRoute}
                        className="underline underline-offset-2"
                      >
                        Open the linked lesson
                      </Link>
                    )}
                  </dd>
                </div>
                <div>
                  <dt className="inline font-semibold text-foreground">
                    Browser requirements:{" "}
                  </dt>
                  <dd className="inline">
                    {lab.capabilities.deviceRequirements.join(" · ")}
                  </dd>
                </div>
                <div>
                  <dt className="inline font-semibold text-foreground">
                    Inputs:{" "}
                  </dt>
                  <dd className="inline">
                    {lab.capabilities.inputModalities.join("; ")}
                  </dd>
                </div>
                <div>
                  <dt className="inline font-semibold text-foreground">
                    Limits:{" "}
                  </dt>
                  <dd className="inline break-words font-mono">
                    {JSON.stringify(lab.capabilities.resourceLimits)}
                  </dd>
                </div>
                <div>
                  <dt className="inline font-semibold text-foreground">
                    Presets:{" "}
                  </dt>
                  <dd className="inline">
                    {lab.capabilities.presets.join(" · ") || "None"}
                  </dd>
                </div>
                <div>
                  <dt className="inline font-semibold text-foreground">
                    Outputs:{" "}
                  </dt>
                  <dd className="inline">
                    {lab.capabilities.visualArtifacts.join(" · ")}
                  </dd>
                </div>
                <div>
                  <dt className="inline font-semibold text-foreground">
                    Evaluation:{" "}
                  </dt>
                  <dd className="inline">
                    {lab.capabilities.evaluators.join(" · ") ||
                      "No evaluator implemented"}
                  </dd>
                </div>
                <div>
                  <dt className="inline font-semibold text-foreground">
                    Exports:{" "}
                  </dt>
                  <dd className="inline">
                    {lab.capabilities.exportFormats.join(" · ") ||
                      "No export implemented"}
                  </dd>
                </div>
                <div>
                  <dt className="inline font-semibold text-foreground">
                    Compute estimate:{" "}
                  </dt>
                  <dd className="inline">
                    {lab.capabilities.computeEstimate.kind} budget from declared
                    input limits; wall time and peak memory have not been
                    measured.
                  </dd>
                </div>
                <div>
                  <dt className="inline font-semibold text-foreground">
                    Data:{" "}
                  </dt>
                  <dd className="inline">{lab.capabilities.dataRevision}</dd>
                </div>
                <div>
                  <dt className="inline font-semibold text-foreground">
                    Model/compute:{" "}
                  </dt>
                  <dd className="inline">{lab.capabilities.modelRevision}</dd>
                </div>
              </dl>
            </details>
          )}
        </details>
      </main>
      <Footer />
    </>
  );
}
