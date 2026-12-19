"use client";

import type { CoordinatedLocalRun } from "@confluence/compute-core/pyodide-run-coordinator";
import { ComparisonMode } from "@/components/comparison/ComparisonMode";
import { HyperparameterComparison, AlgorithmRace, BenchmarkSuite } from "@/components/compare";

interface CompareViewProps {
  runLocalExperiment: <T>(request: Record<string, unknown>, onProgress: (message: string) => void) => CoordinatedLocalRun<T>;
  cancelLocalExperiment: (runHandle: number | string | null) => void;
  baselineAlgorithm?: string;
  baselineFamily?: string;
  algorithm: string;
  datasetName: string;
  noise: number;
  nSamples: number;
}

/**
 * Compare destination (ML_LAB_DESIGN §1/§6): matched-slot comparison first
 * (compatibility-checked, slot A seeded from the Experiment run), with the
 * parameter comparison, algorithm race and benchmark suites preserved
 * below it. The experiment session stays mounted underneath.
 */
export function CompareView({
  runLocalExperiment,
  cancelLocalExperiment,
  baselineAlgorithm,
  baselineFamily,
  algorithm,
  datasetName,
  noise,
  nSamples,
}: CompareViewProps) {
  return (
    <div className="mx-auto w-full max-w-[1400px] space-y-10 p-4 md:p-8">
      <ComparisonMode
        runLocalExperiment={runLocalExperiment}
        cancelLocalExperiment={cancelLocalExperiment}
        baselineAlgorithm={baselineAlgorithm}
        baselineFamily={baselineFamily}
      />
      <div className="border-t border-border pt-6 md:pt-8">
        <HyperparameterComparison
          algorithm={algorithm}
          datasetName={datasetName}
          noise={noise}
          nSamples={nSamples}
          runLocalExperiment={runLocalExperiment}
          cancelLocalExperiment={cancelLocalExperiment}
        />
      </div>
      <div className="border-t border-border pt-6 md:pt-8">
        <AlgorithmRace datasetName={datasetName} noise={noise} nSamples={nSamples} localFirstMode={true} runLocalExperiment={runLocalExperiment} cancelLocalExperiment={cancelLocalExperiment} />
      </div>
      <div className="border-t border-border pt-6 md:pt-8">
        <BenchmarkSuite runLocalExperiment={runLocalExperiment} cancelLocalExperiment={cancelLocalExperiment} />
      </div>
    </div>
  );
}
