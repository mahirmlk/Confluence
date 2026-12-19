"use client";

import React, { useEffect, useId, useState } from "react";
import { useAppStore, ALGORITHMS, HYPERPARAMETER_CONFIGS, FAMILY_DATASETS, type AlgorithmFamily } from "@confluence/ui-core/store";
import { HyperparameterSlider } from "./HyperparameterSlider";
import { DatasetSelector } from "./DatasetSelector";
import { DatasetInfoPanel } from "./DatasetInfoPanel";
import type { DatasetMetaV2 } from "@confluence/api-core/client";
import { isLocalBuiltinClassificationDataset, isLocalSyntheticClassificationDataset, localBuiltin2dDatasetCapability, localBuiltinClassificationCapability } from "@confluence/compute-core/local-dataset-capabilities";

const FAMILY_OPTIONS: { value: AlgorithmFamily; label: string }[] = [
  { value: "classification", label: "Classification" },
  { value: "regression", label: "Regression" },
  { value: "clustering", label: "Clustering" },
  { value: "dim-reduction", label: "Dim. Reduction" },
];

interface PanelSnapshot {
  family: AlgorithmFamily;
  algorithm: string;
  hyperparameters: Record<string, number>;
  datasetName: string;
  noise: number;
  nSamples: number;
}

export function AlgorithmPanel() {
  const {
    family, algorithm, datasetName, hyperparameters, noise, nSamples, resolution, uploadedDatasetId, customDatasetId,
    setFamily, setAlgorithm, setDatasetName, setHyperparameters, setNoise, setNSamples, setResolution,
  } = useAppStore();
  const [selectedDatasetInfo, setSelectedDatasetInfo] = useState<DatasetMetaV2 | null>(null);
  const [taskChangeNote, setTaskChangeNote] = useState("");
  const [resetSnapshot, setResetSnapshot] = useState<PanelSnapshot | null>(null);
  const [modelSearch, setModelSearch] = useState("");
  const familySelectId = useId();
  const modelSearchId = useId();
  const algorithmSelectId = useId();

  const snapshotPanel = (): PanelSnapshot => ({
    family, algorithm, hyperparameters: { ...hyperparameters }, datasetName, noise, nSamples,
  });

  const restorePanel = (snapshot: PanelSnapshot) => {
    setFamily(snapshot.family);
    setAlgorithm(snapshot.algorithm);
    setHyperparameters({ ...snapshot.hyperparameters });
    setDatasetName(snapshot.datasetName);
    setNoise(snapshot.noise);
    setNSamples(snapshot.nSamples);
  };

  const handleReset = () => {
    const hasUnsavedSource = Boolean(uploadedDatasetId || customDatasetId || datasetName === "uploaded" || datasetName === "custom-points");
    if (hasUnsavedSource && typeof window !== "undefined"
      && !window.confirm("Resetting restores the preset for this task and drops the current data-source mapping. Continue?")) {
      return;
    }
    const snapshot = snapshotPanel();
    handleFamilyChange(family);
    setResetSnapshot(snapshot);
    setTaskChangeNote("Preset restored for this task. Use Undo to bring back the previous settings.");
  };

  const handleUndoReset = () => {
    if (!resetSnapshot) return;
    restorePanel(resetSnapshot);
    setResetSnapshot(null);
    setTaskChangeNote("Previous settings restored.");
  };

  const filteredAlgorithms = ALGORITHMS.filter((a) => a.family === family);
  const configs = HYPERPARAMETER_CONFIGS[algorithm] || [];
  const algoConfig = filteredAlgorithms.find((a) => a.name === algorithm);
  const localDatasetCapability = family === "dim-reduction"
    || (family === "classification" && isLocalSyntheticClassificationDataset(datasetName))
    ? localBuiltin2dDatasetCapability(datasetName)
    : null;
  const registeredClassificationCapability = family === "classification" && isLocalBuiltinClassificationDataset(datasetName)
    ? localBuiltinClassificationCapability(datasetName)
    : null;

  useEffect(() => {
    if (family === "regression" && datasetName !== "sine" && nSamples > 442) setNSamples(442);
    if (registeredClassificationCapability && nSamples > registeredClassificationCapability.rows) {
      setNSamples(registeredClassificationCapability.rows);
    }
  }, [family, datasetName, nSamples, setNSamples, registeredClassificationCapability]);

  const handleFamilyChange = (newFamily: AlgorithmFamily) => {
    // Keep compatible values where the new task allows them, and say plainly
    // what had to be replaced (ML_LAB_DESIGN §3 setup folder).
    const compatibleAlgo = ALGORITHMS.find((a) => a.name === algorithm && a.family === newFamily);
    const first = compatibleAlgo ?? ALGORITHMS.find((a) => a.family === newFamily);
    const datasetKept = FAMILY_DATASETS[newFamily].includes(datasetName);
    const nextDataset = datasetKept ? datasetName : FAMILY_DATASETS[newFamily][0];
    setFamily(newFamily);
    if (first) {
      setAlgorithm(first.name);
      const defaultParams: Record<string, number> = {};
      (HYPERPARAMETER_CONFIGS[first.name] || []).forEach((c) => {
        defaultParams[c.name] = c.default;
      });
      setHyperparameters(defaultParams);
    }
    setDatasetName(nextDataset);
    const familyLabel = FAMILY_OPTIONS.find((o) => o.value === newFamily)?.label ?? newFamily;
    setTaskChangeNote(
      compatibleAlgo
        ? `Task changed to ${familyLabel}. Model ${first?.label ?? algorithm} and ${datasetKept ? `dataset ${nextDataset}` : `dataset reset to ${nextDataset}`}.`
        : `Task changed to ${familyLabel}: model reset to ${first?.label ?? "—"}${datasetKept ? `, dataset ${nextDataset} kept` : `, dataset reset to ${nextDataset}`}.`,
    );
    setResetSnapshot(null);
  };

  const handleAlgorithmChange = (newAlgo: string) => {
    setAlgorithm(newAlgo);
    const defaultParams: Record<string, number> = {};
    (HYPERPARAMETER_CONFIGS[newAlgo] || []).forEach((c) => {
      defaultParams[c.name] = c.default;
    });
    setHyperparameters(defaultParams);
  };

  // Human-readable parameter names and direction-correct explanations.
  // Regularization direction differs by algorithm family: C is inverse
  // strength (smaller = stronger), alpha is direct strength (larger =
  // stronger) — these entries must not be conflated.
  const PARAM_HELP: Record<string, { label: string; help: string }> = {
    C: { label: "Regularization strength", help: "Inverse regularization strength. Smaller values penalize large coefficients more strongly; larger values fit the training data more closely." },
    "ridge:alpha": { label: "Regularization strength", help: "L2 penalty weight. Larger values shrink coefficients more strongly toward zero." },
    "lasso:alpha": { label: "Regularization strength", help: "L1 penalty weight. Larger values shrink coefficients more and can set weak ones exactly to zero." },
    "elastic-net:alpha": { label: "Regularization strength", help: "Overall penalty weight mixing L1 and L2. Larger values shrink coefficients more strongly." },
    "perceptron:alpha": { label: "L2 regularization strength", help: "Weight decay applied at each update. Larger values shrink the weights more between corrections." },
    "gaussian-process-regressor:alpha": { label: "Noise level (alpha)", help: "Noise added to the training covariance diagonal. Larger values smooth the fit and increase posterior uncertainty." },
    alpha: { label: "Regularization strength", help: "Penalty weight. Larger values shrink coefficients more strongly." },
    n_neighbors: { label: "Neighbors considered", help: "Number of nearest training examples used for each prediction. Larger values smooth predictions; smaller values follow local detail." },
    max_depth: { label: "Maximum tree depth", help: "Deepest level a tree may split. Deeper trees represent more complex boundaries but can overfit." },
    n_estimators: { label: "Number of trees", help: "How many trees are averaged. More trees usually stabilize predictions, with diminishing returns." },
    var_smoothing: { label: "Variance smoothing", help: "Fraction of the largest feature variance added to every feature variance for numerical stability." },
    reg_param: { label: "Covariance regularization", help: "Blends the full covariance (0) toward a spherical one (1). Higher values assume classes are rounder." },
    length_scale: { label: "Kernel length scale", help: "Distance over which the kernel function varies. Smaller values follow local wiggles; larger values give smoother functions." },
    hidden_layer_sizes: { label: "Hidden units", help: "Number of units in the single hidden layer used by this lab's local MLP." },
    l1_ratio: { label: "L1 / L2 mix", help: "ElasticNet blend: 0 is pure L2 (ridge-like), 1 is pure L1 (lasso-like)." },
    degree: { label: "Polynomial degree", help: "Degree of the polynomial kernel. Higher degrees bend the boundary more sharply." },
    n_clusters: { label: "Number of clusters", help: "How many clusters the method forms from the displayed points." },
    eps: { label: "Neighborhood radius (eps)", help: "DBSCAN search radius. Larger values merge more points into clusters and leave less noise." },
    min_samples: { label: "Minimum samples", help: "Minimum points inside the radius for a DBSCAN core point. Larger values require denser groups." },
    perplexity: { label: "Perplexity", help: "Smooth balance between local and global structure in t-SNE. Values around 5–50 suit most small datasets." },
  };
  const paramHelp = (algo: string, param: string): { label: string; help: string } =>
    PARAM_HELP[`${algo}:${param}`] ?? PARAM_HELP[param] ?? { label: param, help: "Tunable setting for this model. The valid range is shown below the slider." };

  const modelGroups: [string, (typeof filteredAlgorithms)[number][]][] = (() => {
    const query = modelSearch.trim().toLowerCase();
    const visible = filteredAlgorithms.filter((a) =>
      !query || a.label.toLowerCase().includes(query) || a.name.toLowerCase().includes(query) || a.taxonomyTag.toLowerCase().includes(query) || a.description.toLowerCase().includes(query));
    const ensured = algoConfig && !visible.some((a) => a.name === algoConfig.name) ? [...visible, algoConfig] : visible;
    const groups = new Map<string, (typeof filteredAlgorithms)[number][]>();
    for (const item of filteredAlgorithms) {
      if (!ensured.some((a) => a.name === item.name)) continue;
      const list = groups.get(item.taxonomyTag) ?? [];
      list.push(item);
      groups.set(item.taxonomyTag, list);
    }
    return [...groups.entries()];
  })();

  const handleParamChange = (name: string, value: number) => {
    setHyperparameters({ ...hyperparameters, [name]: value });
  };

  return (
    <div className="space-y-8 p-5">
      <section aria-labelledby="cfg-dataset-title" className="space-y-4">
        <h2 id="cfg-dataset-title" className="text-base font-semibold text-foreground">Dataset</h2>
        <DatasetSelector onDatasetInfo={setSelectedDatasetInfo} />

        {selectedDatasetInfo && (
          <div className="rounded-xl border border-border p-4">
            <DatasetInfoPanel dataset={selectedDatasetInfo} />
          </div>
        )}

        <div className="space-y-3">
          <h3 className="text-sm font-semibold text-foreground">Dataset settings</h3>
          {registeredClassificationCapability ? (
            <p className="text-sm leading-relaxed text-muted-foreground">The registered scikit-learn {datasetName} observations are used unchanged. Noise is fixed at zero so plotted values retain their source semantics.</p>
          ) : family !== "regression" || datasetName === "sine" ? (
            <HyperparameterSlider
              label={family === "dim-reduction" || (family === "classification" && isLocalSyntheticClassificationDataset(datasetName)) ? "Noise / generator scale" : "Noise"}
              description="How much random scatter is added when the seeded dataset is generated. Higher noise makes classes overlap more, so no boundary can separate them perfectly."
              value={noise}
              min={0}
              max={5}
              step={0.1}
              onChange={(v) => setNoise(v)}
            />
          ) : (
            <p className="text-sm leading-relaxed text-muted-foreground">The bundled Diabetes observations are used unchanged. Synthetic target noise applies only to the sine dataset.</p>
          )}
          {registeredClassificationCapability && (
            <p className="text-sm leading-relaxed text-muted-foreground">{registeredClassificationCapability.rows} bundled rows · {registeredClassificationCapability.featureNames.join(" and ")} · {registeredClassificationCapability.classCount} target classes. Subsampling is deterministic and never fetches data from the network.</p>
          )}
          {localDatasetCapability && (family === "dim-reduction" || family === "classification") && (
            <p className="text-sm leading-relaxed text-muted-foreground">
              {localDatasetCapability.source} · {localDatasetCapability.classCount} classes · {localDatasetCapability.inputFeatures} numeric input features. {localDatasetCapability.generatorParameter}
            </p>
          )}
          <HyperparameterSlider
            label="Samples"
            description="Number of observations generated or subsampled for this run. More samples give a clearer picture but take longer to compute."
            value={nSamples}
            min={50}
            max={registeredClassificationCapability?.rows ?? (family === "regression" && datasetName !== "sine" ? 442 : 2000)}
            step={registeredClassificationCapability ? 1 : 50}
            onChange={(v) => setNSamples(v)}
          />
          <button
            type="button"
            onClick={() => {
              setNoise(0.3);
              setNSamples(registeredClassificationCapability?.rows ?? (family === "regression" && datasetName !== "sine" ? 442 : 150));
            }}
            className="inline-flex min-h-11 items-center rounded-lg border border-border px-3 text-sm font-medium text-muted-foreground transition-colors duration-150 hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            Reset dataset settings to defaults
          </button>
        </div>
      </section>

      <section aria-labelledby="cfg-model-title" className="space-y-4 border-t border-border pt-8">
        <h2 id="cfg-model-title" className="text-base font-semibold text-foreground">Model</h2>
        <div className="space-y-2">
          <label htmlFor={familySelectId} className="text-sm font-medium text-foreground">Task</label>
          <select
            id={familySelectId}
            value={family}
            onChange={(e) => handleFamilyChange(e.target.value as AlgorithmFamily)}
            className="min-h-11 w-full rounded-lg border border-border bg-background px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            {FAMILY_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>{opt.label}</option>
            ))}
          </select>
          {taskChangeNote && <p role="status" className="text-[13px] leading-relaxed text-muted-foreground">{taskChangeNote}</p>}
        </div>

        <div className="space-y-2">
          <label htmlFor={modelSearchId} className="text-sm font-medium text-foreground">Search models</label>
          <input
            id={modelSearchId}
            type="search"
            value={modelSearch}
            onChange={(e) => setModelSearch(e.target.value)}
            placeholder="Search by name, family or keyword…"
            className="min-h-11 w-full rounded-lg border border-border bg-background px-3 text-sm text-foreground placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          />
        </div>

        <div className="space-y-2">
          <label htmlFor={algorithmSelectId} className="text-sm font-medium text-foreground">Algorithm</label>
          <select
            id={algorithmSelectId}
            value={algorithm}
            onChange={(e) => handleAlgorithmChange(e.target.value)}
            className="min-h-11 w-full rounded-lg border border-border bg-background px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            {modelGroups.map(([tag, items]) => (
              <optgroup key={tag} label={tag}>
                {items.map((a) => (
                  <option key={a.name} value={a.name}>{a.label}</option>
                ))}
              </optgroup>
            ))}
          </select>
          {algoConfig && (
            <p className="text-sm leading-relaxed text-muted-foreground">{algoConfig.description}</p>
          )}
        </div>
      </section>

      <section aria-labelledby="cfg-params-title" className="space-y-4 border-t border-border pt-8">
        <h2 id="cfg-params-title" className="text-base font-semibold text-foreground">Parameters</h2>
        {configs.length > 0 ? configs.map((config) => {
          const help = paramHelp(algorithm, config.name);
          return (
            <HyperparameterSlider
              key={`${algorithm}-${config.name}`}
              label={help.label}
              description={help.help}
              value={hyperparameters[config.name] ?? config.default}
              min={config.min}
              max={config.max}
              step={config.step}
              defaultValue={config.default}
              logScale={config.min > 0 && config.max / config.min >= 100}
              onChange={(v) => handleParamChange(config.name, v)}
            />
          );
        }) : (
          <p className="text-sm leading-relaxed text-muted-foreground">This model has no tunable parameters in the lab — its behavior is fixed once fitted.</p>
        )}
        <div className="flex flex-wrap items-center gap-2 pt-1">
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex min-h-11 items-center rounded-lg border border-border px-3 text-sm font-medium transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            Reset preset
          </button>
          {resetSnapshot && (
            <button
              type="button"
              onClick={handleUndoReset}
              className="inline-flex min-h-11 items-center rounded-lg border border-border px-3 text-sm font-medium transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              Undo reset
            </button>
          )}
        </div>
      </section>

      <section aria-labelledby="cfg-training-title" className="space-y-4 border-t border-border pt-8">
        <h2 id="cfg-training-title" className="text-base font-semibold text-foreground">Training and evaluation</h2>
        <HyperparameterSlider
          label="Grid resolution"
          description="Resolution of the prediction grid behind classification and regression surfaces. Higher values draw smoother boundaries but take longer to compute."
          value={resolution}
          min={20}
          max={160}
          step={10}
          formatValue={(v) => `${v} × ${v}`}
          onChange={(v) => setResolution(v)}
        />
        <p className="text-sm leading-relaxed text-muted-foreground">
          Held-out metrics in Performance use a deterministic split that is fixed for a given dataset and seed, so repeated runs are comparable. The plotted surface always shows the fitted (training) view — it is a visualization, not a held-out score. Feature scaling is applied inside the local pipelines where the method requires it, and the exact preprocessing is reported with each result.
        </p>
        <p className="text-sm leading-relaxed text-muted-foreground">
          Cross-validation folds, alternative splits and custom seeds are available for supported analyses in Model details and Diagnostics; they are not separate switches here because the local worker fixes its evaluation protocol so that comparisons stay controlled.
        </p>
      </section>

      <details className="group border-t border-border pt-6">
        <summary className="cursor-pointer text-base font-semibold text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">Advanced settings</summary>
        <div className="mt-4 space-y-3 text-sm leading-relaxed text-muted-foreground">
          {algoConfig && (
            <div className="flex flex-wrap gap-2">
              <span className="rounded-md bg-surface-2 px-2 py-0.5 font-mono text-xs text-muted-foreground">
                Family: {algoConfig.taxonomyTag}
              </span>
              {algoConfig.complexity && (
                <>
                  <span className="rounded-md bg-surface-2 px-2 py-0.5 font-mono text-xs text-muted-foreground">
                    Training: {algoConfig.complexity.fit}
                  </span>
                  <span className="rounded-md bg-surface-2 px-2 py-0.5 font-mono text-xs text-muted-foreground">
                    Prediction: {algoConfig.complexity.predict}
                  </span>
                </>
              )}
            </div>
          )}
          <p>
            Runs are seeded and reproducible: the same dataset, parameters and grid resolution produce the same result in this browser. Runtime versions, the seed and the exact request behind a result are listed under “Result provenance and runtime details” below the chart.
          </p>
          <p>
            Imported CSV rows, pasted tables, drawn points and generated data are prepared in Experiment controls and stay in this browser unless you explicitly choose a server run.
          </p>
        </div>
      </details>
    </div>
  );
}
