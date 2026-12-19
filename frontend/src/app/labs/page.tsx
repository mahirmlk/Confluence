import { Navbar } from "@/components/layout/Navbar";
import { Footer } from "@/components/layout/Footer";
import { COMPUTE_LABELS, LAB_MODULES } from "@confluence/module-registry";
import Bench from "@/components/bench/Bench";

export const metadata = {
  title: "The lab bench | Confluence",
  description:
    "Try a small experiment, check a prediction and take it into a full machine learning workbench.",
};

const joinList = (values?: readonly string[]) =>
  values && values.length > 0 ? values.join(", ") : undefined;

const formatLimits = (limits?: Readonly<Record<string, unknown>>) => {
  if (!limits) return undefined;
  const entries = Object.entries(limits).filter(([, value]) => value !== undefined);
  return entries.length > 0
    ? entries.map(([name, value]) => `${name}: ${JSON.stringify(value)}`).join("; ")
    : undefined;
};

export default function LabsPage() {
  return (
    <>
      <Navbar />
      <main id="main">
        <Bench
          routes={LAB_MODULES.map((module) => ({
            id: module.id,
            title: module.title,
            href: module.href,
            compute: COMPUTE_LABELS[module.compute],
            evidence: module.evidence,
            modes: joinList(module.capabilities?.supportedModes),
            inputs: joinList(module.capabilities?.inputModalities),
            limits: formatLimits(module.capabilities?.resourceLimits),
            presets: joinList(module.capabilities?.presets),
            outputs: joinList(module.capabilities?.visualArtifacts),
            evaluation: joinList(module.capabilities?.evaluators),
            exports: joinList(module.capabilities?.exportFormats),
            dataRevision: module.capabilities?.dataRevision,
            modelRevision: module.capabilities?.modelRevision,
            learningHref: module.learningLink?.href,
            learningLabel: module.learningLink?.label,
            browserRequirements: joinList(module.capabilities?.deviceRequirements),
            defaultPreset: module.capabilities?.defaultPresetId,
          }))}
        />
      </main>
      <Footer />
    </>
  );
}
