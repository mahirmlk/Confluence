export interface BuilderLayerSpec {
  units: number;
  activation: string;
  dropout?: number;
}

export interface ArchitectureSummary {
  inputDim: number;
  outputDim: number;
  hiddenLayers: number;
  shapes: Array<[number, number]>;
  paramCounts: number[];
  totalParams: number;
  memoryBytes: number;
}

export type ArchitectureValidation =
  | { ok: true; errors: string[]; summary: ArchitectureSummary }
  | { ok: false; errors: string[]; summary: null };

declare const spec: {
  ACTIVATIONS: readonly string[];
  MAX_HIDDEN_LAYERS: number;
  MIN_UNITS: number;
  MAX_UNITS: number;
  MAX_DROPOUT: number;
  MAX_PARAMETERS: number;
  validateArchitecture(layers: BuilderLayerSpec[], inputDim?: number): ArchitectureValidation;
  assertValidArchitecture(layers: BuilderLayerSpec[], inputDim?: number): ArchitectureSummary;
};

export = spec;
