export interface LocalPythonCodeInput {
  algorithm: string;
  datasetName: string;
  hyperparameters: Record<string, number>;
  noise: number;
  nSamples: number;
  resolution: number;
}

export type LocalPythonCodeResult =
  | { supported: true; language: "python"; code: string }
  | { supported: false; reason: string };

export function generateLocalPythonCode(input: LocalPythonCodeInput): LocalPythonCodeResult;
