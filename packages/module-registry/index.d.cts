export interface LabModule {
  id: string;
  title: string;
  href: string;
  category: string;
  description: string;
  compute: "javascript" | "pyodide" | "tensorflow-worker" | "sandbox";
  evidence: string;
  learningLink?: { href: string; label: string };
  capabilities?: {
    capabilitySchemaVersion: number;
    configSchemaVersion: number;
    defaultPresetId: string;
    lessonRoute: string;
    engineId: string;
    deviceRequirements: readonly string[];
    exports: readonly { format: string; implemented: true }[];
    computeEstimate: {
      kind: "analytic" | "bounded-local";
      basis: "resourceLimits";
      status: "not-measured";
      wallClockMs: null;
      peakMemoryBytes: null;
    };
    supportedModes: readonly string[];
    inputModalities: readonly string[];
    schemaVersion?: number;
    resourceLimits: Readonly<Record<string, unknown>>;
    presets: readonly string[];
    visualArtifacts: readonly string[];
    evaluators: readonly string[];
    exportFormats: readonly string[];
    dataRevision: string;
    modelRevision: string;
  };
}

export const LAB_MODULES: readonly LabModule[];
export const COMPUTE_LABELS: Readonly<Record<LabModule["compute"], string>>;
