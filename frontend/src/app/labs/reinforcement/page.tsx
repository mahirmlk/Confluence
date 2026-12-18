"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import {
  ACTIONS,
  DEFAULT_GRID,
  evaluateGreedy,
  transitionOutcomes,
  valueIteration,
  type Action,
  type Algorithm,
  type GridConfig,
  type TrainingResult,
} from "@confluence/rl-core/gridworld";
import { JavaScriptRunCoordinator } from "@confluence/compute-core/javascript-run-coordinator";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import type { ExperimentEvent, JavaScriptRuntimeProvenance } from "@confluence/schemas/worker-contract";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import { DeepRlSection } from "./DeepRlSection";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";

const arrows: Record<Action, string> = { up: "↑", right: "→", down: "↓", left: "←" };
const BELLMAN_TEX = "V(s)\\leftarrow\\max_a\\sum_{s'}P(s'\\mid s,a)\\left[r+\\gamma V(s')\\right]";
const QLEARN_TEX = "Q(s,a)\\leftarrow Q(s,a)+\\alpha\\left[r+\\gamma\\max_{a'}Q(s',a')-Q(s,a)\\right]";
const SARSA_TEX = "Q(s,a)\\leftarrow Q(s,a)+\\alpha\\left[r+\\gamma Q(s',a')-Q(s,a)\\right]";
const cellLabel = (state: number, width: number) => `row ${Math.floor(state / width) + 1}, column ${state % width + 1}`;
type ComparisonResult = Array<{
  algorithm: Algorithm;
  seed: number;
  training: { interactions: number };
  evaluation: ReturnType<typeof evaluateGreedy>;
}>;
type CompletedGridRun = {
  runId: string;
  createdAt: string;
  provenance: JavaScriptRuntimeProvenance;
  payload: Record<string, unknown>;
};

export default function ReinforcementLabPage() {
  const [config, setConfig] = useState<GridConfig>({ ...DEFAULT_GRID, obstacles: [...DEFAULT_GRID.obstacles] });
  const [editMode, setEditMode] = useState<"inspect" | "obstacle" | "start" | "goal">("inspect");
  const [selectedState, setSelectedState] = useState(DEFAULT_GRID.start);
  const [algorithm, setAlgorithm] = useState<Algorithm>("q-learning");
  const [seed, setSeed] = useState(41);
  const [alpha, setAlpha] = useState(0.25);
  const [epsilon, setEpsilon] = useState(0.15);
  const [budget, setBudget] = useState(5000);
  const [training, setTraining] = useState<TrainingResult | null>(null);
  const [comparison, setComparison] = useState<ComparisonResult | null>(null);
  const [traceIndex, setTraceIndex] = useState(0);
  const [error, setError] = useState("");
  const [running, setRunning] = useState(false);
  const [runStatus, setRunStatus] = useState("");
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [completedRun, setCompletedRun] = useState<CompletedGridRun | null>(null);
  const [prediction, setPrediction] = useState<"high" | "mid" | "low" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [showValues, setShowValues] = useState(true);
  const [showPolicy, setShowPolicy] = useState(true);
  const equationHtml = useMemo(() => ({
    bellman: katex.renderToString(BELLMAN_TEX, { throwOnError: false }),
    qlearn: katex.renderToString(QLEARN_TEX, { throwOnError: false }),
    sarsa: katex.renderToString(SARSA_TEX, { throwOnError: false }),
  }), []);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  const activeRunRef = useRef<string | null>(null);
  const generationRef = useRef(0);

  function coordinator() {
    return coordinatorRef.current ?? (coordinatorRef.current = new JavaScriptRunCoordinator({
      "reinforcement-learning": () => new Worker(new URL("./reinforcement.worker.ts", import.meta.url), { type: "module", name: "confluence-reinforcement-lab" }),
    }));
  }

  function cancelActiveRun() {
    generationRef.current++;
    const runId = activeRunRef.current;
    activeRunRef.current = null;
    if (runId) void coordinatorRef.current?.cancel(runId);
    setRunning(false);
  }

  useEffect(() => () => {
    generationRef.current++;
    if (activeRunRef.current) void coordinatorRef.current?.cancel(activeRunRef.current);
  }, []);

  const plan = useMemo(() => valueIteration(config), [config]);
  const currentTrace = training?.finalEpisodeTrace ?? [];
  const visibleTraceIndex = Math.min(traceIndex, Math.max(0, currentTrace.length - 1));
  const activeTransition = currentTrace[visibleTraceIndex];
  const evaluation = training ? evaluateGreedy(config, training.q, { episodes: 30, seed: seed ^ 0x5f3759df }) : null;

  function changeConfig(update: (current: GridConfig) => GridConfig) {
    cancelActiveRun();
    setConfig((current) => update(current));
    setTraining(null);
    setComparison(null);
    setCompletedRun(null);
    setTraceIndex(0);
    setError("");
    setPredictionChecked(false);
  }

  function editCell(state: number) {
    setSelectedState(state);
    if (editMode === "inspect") return;
    if (editMode === "start" || editMode === "goal") {
      const key = editMode;
      if (state === (key === "start" ? config.goal : config.start) || config.obstacles.includes(state)) return;
      changeConfig((current) => ({ ...current, [key]: state }));
      return;
    }
    if (state === config.start || state === config.goal) return;
    changeConfig((current) => ({
      ...current,
      obstacles: current.obstacles.includes(state)
        ? current.obstacles.filter((obstacle) => obstacle !== state)
        : [...current.obstacles, state],
    }));
  }

  function runTraining() {
    cancelActiveRun();
    const generation = generationRef.current;
    setTraining(null);
    setComparison(null);
    setCompletedRun(null);
    setError("");
    setRunning(true);
    setRunStatus("Starting the bounded gridworld worker…");
    setComputeEstimate(null);
    const run = coordinator().start<{ operation: "train"; value: TrainingResult }>("reinforcement-learning", {
      operation: "train", config: { ...config, obstacles: [...config.obstacles] }, algorithm,
      options: { seed, interactionBudget: budget, alpha, epsilon, maxEpisodeSteps: 100 },
    }, (event: ExperimentEvent) => {
      if (generation !== generationRef.current) return;
      if (event.type === "queued") setRunStatus(event.message);
      if (event.type === "started") setRunStatus("The seeded tabular learner is running in a dedicated local worker.");
    }, (estimate) => {
      if (generation === generationRef.current) setComputeEstimate(estimate);
    });
    activeRunRef.current = run.runId;
    void run.promise.then(({ result, provenance, completedAt }) => {
      if (generation !== generationRef.current) return;
      const value = result?.value;
      if (result?.operation !== "train" || !value || value.algorithm !== algorithm || value.seed !== seed
        || value.interactionBudget !== budget || !Array.isArray(value.q) || value.q.length !== config.width * config.height
        || value.q.some((row) => !Array.isArray(row) || row.length !== ACTIONS.length || row.some((item) => !Number.isFinite(item)))
        || !Array.isArray(value.episodes) || value.interactions !== budget
        || !Array.isArray(value.finalEpisodeTrace)) throw new Error("The local worker returned an invalid Q-learning result.");
      setTraining(value);
      setComparison(null);
      setCompletedRun({
        runId: run.runId,
        createdAt: completedAt,
        provenance: { ...provenance },
        payload: { config: { ...config, obstacles: [...config.obstacles] }, operation: "train", algorithm, options: { seed, interactionBudget: budget, alpha, epsilon, maxEpisodeSteps: 100 }, result: value },
      });
      setTraceIndex(0);
      setRunStatus(`Local worker completed the requested interaction budget${provenance.worker_elapsed_ms !== undefined ? ` in ${provenance.worker_elapsed_ms} ms` : ""}.`);
    }).catch((caught: unknown) => {
      if (generation === generationRef.current && !(caught instanceof DOMException && caught.name === "AbortError")) {
        setError(caught instanceof Error ? caught.message : "The experiment could not run.");
      }
    }).finally(() => {
      if (generation === generationRef.current) { activeRunRef.current = null; setRunning(false); }
    });
  }

  function runComparison() {
    cancelActiveRun();
    const generation = generationRef.current;
    setTraining(null);
    setComparison(null);
    setCompletedRun(null);
    setError("");
    setRunning(true);
    setRunStatus("Starting the matched-seed comparison worker…");
    setComputeEstimate(null);
    const run = coordinator().start<{ operation: "compare"; value: ComparisonResult }>("reinforcement-learning", {
      operation: "compare", config: { ...config, obstacles: [...config.obstacles] },
      options: { seeds: [seed, seed + 1, seed + 2, seed + 3], interactionBudget: budget, alpha, epsilon, evaluationEpisodes: 30, maxEpisodeSteps: 100 },
    }, (event: ExperimentEvent) => {
      if (generation !== generationRef.current) return;
      if (event.type === "queued") setRunStatus(event.message);
      if (event.type === "started") setRunStatus("Two algorithms are running over four paired seeds in a dedicated local worker.");
    }, (estimate) => {
      if (generation === generationRef.current) setComputeEstimate(estimate);
    });
    activeRunRef.current = run.runId;
    void run.promise.then(({ result, provenance, completedAt }) => {
      if (generation !== generationRef.current) return;
      const value = result?.value;
      if (result?.operation !== "compare" || !Array.isArray(value) || value.length !== 8
        || value.some((row) => !["q-learning", "sarsa"].includes(row.algorithm) || !Number.isInteger(row.seed)
          || !Number.isFinite(row.evaluation.taskSuccessRate) || !Number.isFinite(row.evaluation.meanShapedReturn)
          || !Number.isInteger(row.training.interactions) || row.training.interactions < 0 || row.training.interactions > budget)) {
        throw new Error("The local worker returned an invalid paired comparison result.");
      }
      setComparison(value);
      setTraining(null);
      setCompletedRun({
        runId: run.runId,
        createdAt: completedAt,
        provenance,
        payload: { config: { ...config, obstacles: [...config.obstacles] }, operation: "compare", options: { seeds: [seed, seed + 1, seed + 2, seed + 3], interactionBudget: budget, alpha, epsilon, evaluationEpisodes: 30, maxEpisodeSteps: 100 }, result: value },
      });
      setRunStatus(`Local worker completed the eight paired runs${provenance.worker_elapsed_ms !== undefined ? ` in ${provenance.worker_elapsed_ms} ms` : ""}.`);
    }).catch((caught: unknown) => {
      if (generation === generationRef.current && !(caught instanceof DOMException && caught.name === "AbortError")) {
        setError(caught instanceof Error ? caught.message : "The comparison could not run.");
      }
    }).finally(() => {
      if (generation === generationRef.current) { activeRunRef.current = null; setRunning(false); }
    });
  }

  function reset() {
    cancelActiveRun();
    setTraining(null);
    setComparison(null);
    setCompletedRun(null);
    setTraceIndex(0);
    setError("");
    setPredictionChecked(false);
  }

  const actualSuccessBand: "high" | "mid" | "low" | null = !evaluation ? null
    : evaluation.taskSuccessRate >= 0.8 ? "high" : evaluation.taskSuccessRate >= 0.3 ? "mid" : "low";
  function exportPython() {
    const cfg = config;
    const lines = [
      "# Recompute value iteration for the current MDP in plain Python and compare with the lesson.",
      `W, H = ${cfg.width}, ${cfg.height}`,
      `START, GOAL = ${cfg.start}, ${cfg.goal}`,
      `OBSTACLES = {${cfg.obstacles.join(", ")}}`,
      `SLIP, GAMMA = ${cfg.slipProbability}, ${cfg.discount}`,
      `STEP_R, GOAL_R = ${cfg.stepReward}, ${cfg.goalReward}`,
      "ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]",
      "def move(state, action):",
      "    row, col = divmod(state, W)",
      "    nr, nc = row + action[0], col + action[1]",
      "    if not (0 <= nr < H and 0 <= nc < W): return state",
      "    nxt = nr * W + nc",
      "    return state if nxt in OBSTACLES else nxt",
      "def reward(next_state):",
      "    return GOAL_R if next_state == GOAL else STEP_R",
      "def outcomes(state, action_index):",
      "    merged = {}",
      "    for j, act in enumerate(ACTIONS):",
      "        p = (1 - SLIP) if j == action_index else SLIP / 3",
      "        nxt = move(state, act)",
      "        merged[nxt] = merged.get(nxt, 0.0) + p",
      "    return merged.items()",
      "values = [0.0] * (W * H)",
      "residual, iterations = float('inf'), 0",
      "while residual > 1e-10 and iterations < 10000:",
      "    residual = 0.0",
      "    new_values = values[:]",
      "    for state in range(W * H):",
      "        if state == GOAL or state in OBSTACLES: continue",
      "        best = max(sum(p * (reward(ns) + (0.0 if ns == GOAL else GAMMA * values[ns])) for ns, p in outcomes(state, a)) for a in range(4))",
      "        new_values[state] = best",
      "        residual = max(residual, abs(best - values[state]))",
      "    values = new_values",
      "    iterations += 1",
      `print(f"V(start) recomputed={values[START]:.4f} lesson computed: {plan.values[cfg.start].toFixed(4)}")`,
      `print(f"sweeps recomputed={iterations} lesson computed: {plan.iterations}")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "rl-value-iteration-recompute.py";
    anchor.click();
    globalThis.setTimeout(() => URL.revokeObjectURL(url), 0);
  }

  async function exportCompletedRun() {
    if (!completedRun) return;
    try {
      const envelope = await createRunArtifactEnvelope({
        run_id: completedRun.runId,
        module_id: "reinforcement-learning",
        execution_mode: "deterministic-simulation",
        created_at: completedRun.createdAt,
        engine_id: "JavaScriptEngine",
        config_field: "config",
        provenance: { ...completedRun.provenance },
        payload: completedRun.payload,
      });
      const url = URL.createObjectURL(new Blob([JSON.stringify(envelope, null, 2)], { type: "application/json" }));
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `confluence-gridworld-${completedRun.runId}.json`;
      anchor.click();
      globalThis.setTimeout(() => URL.revokeObjectURL(url), 0);
      setRunStatus("Portable run artifact downloaded with SHA-256 checksums. It contains the exact grid, settings, result and worker provenance.");
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The run artifact could not be created.");
    }
  }

  const obstacles = new Set(config.obstacles);
  return (
    <main className="min-h-screen bg-[#f6f4ef] px-4 py-8 text-[#17221e] sm:px-8">
      <div className="mx-auto max-w-7xl">
        <header className="mb-8 max-w-3xl">
          <p className="text-xs font-bold uppercase tracking-[0.22em] text-emerald-800">Research lab · RL-01</p>
          <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Reinforcement learning</h1>
          <p className="mt-4 text-base leading-7 text-slate-700">Change an MDP, calculate its optimal values, then compare two temporal-difference learners. Every transition and number below comes from this seeded local gridworld.</p>
          <p className="mt-2 text-sm text-slate-600">This is a small tabular teaching environment. It shows classical model-based planning and model-free control; it does not represent the scale or objective of language-model post-training.</p>
          <p className="mt-2 text-xs font-medium text-emerald-900">Deterministic simulation · seeded gridworld computed locally in a worker; no network, provider, or recorded replay is involved.</p>
        </header>

        <section className="mb-5 rounded-2xl border border-[#d8ded8] bg-white p-5 shadow-sm sm:p-6" aria-labelledby="predict-title">
          <h2 id="predict-title" className="text-lg font-semibold">Predict before you train</h2>
          <p className="mt-2 text-sm leading-6 text-slate-600">
            Predict the greedy task-success band after training with the current algorithm and settings: at least 80% of 30 greedy evaluation episodes reaching the goal, 30–80%, or under 30%. The check grades against the measured greedy evaluation in section 03. Changing the MDP, algorithm, seed, α, ε, or budget resets your prediction.
          </p>
          <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Greedy success prediction">
            {([["high", "at least 80% success"], ["mid", "30–80% success"], ["low", "under 30% success"]] as const).map(([option, label]) => (
              <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-lg px-3 py-2 text-sm font-medium ${prediction === option ? "bg-emerald-100 text-emerald-950" : "bg-slate-100 text-slate-700 hover:bg-slate-200"}`}>{label}</button>
            ))}
            <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !evaluation} className="rounded-lg bg-emerald-800 px-4 py-2 text-sm font-semibold text-white disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
          </div>
          {predictionChecked && evaluation && actualSuccessBand && (
            <p role="status" className="mt-2 text-sm text-slate-800">{prediction === actualSuccessBand
              ? `Correct: measured greedy success is ${(evaluation.taskSuccessRate * 100).toFixed(0)}% over 30 episodes (mean shaped return ${evaluation.meanShapedReturn.toFixed(3)}).`
              : `Not this time: measured greedy success is ${(evaluation.taskSuccessRate * 100).toFixed(0)}%. Compare the learned greedy policy arrows with the value-iteration policy in section 02 — where they disagree, the TD estimate had not converged.`}</p>
          )}
          <ol className="mt-4 grid gap-2 text-xs leading-5 text-slate-600 sm:grid-cols-3">
            <li><strong className="text-slate-900">1. Edit the MDP</strong> — start, goal, obstacles, slip, discount, and rewards define the environment (section 01).</li>
            <li><strong className="text-slate-900">2. Plan exactly</strong> — Bellman backups compute V and the greedy policy (section 02).</li>
            <li><strong className="text-slate-900">3. Learn from samples</strong> — Q-learning or SARSA from seeded transitions, then greedy evaluation (section 03).</li>
          </ol>
        </section>

        <div className="grid gap-5 lg:grid-cols-[minmax(0,1.2fr)_minmax(360px,0.8fr)]">
          <section className="rounded-2xl border border-[#d8ded8] bg-white p-5 shadow-sm sm:p-6" aria-labelledby="environment-title">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div><p className="text-xs font-semibold uppercase tracking-widest text-slate-500">01 · Environment</p><h2 id="environment-title" className="mt-1 text-xl font-semibold">Gridworld MDP</h2></div>
              <button onClick={reset} className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium hover:bg-slate-50">Reset run</button>
            </div>
            <div className="mt-4 flex flex-wrap gap-2" aria-label="Grid editing mode">
              {(["inspect", "obstacle", "start", "goal"] as const).map((mode) => (
                <button key={mode} onClick={() => setEditMode(mode)} disabled={running} aria-pressed={editMode === mode} className={`rounded-lg px-3 py-2 text-sm capitalize disabled:opacity-50 ${editMode === mode ? "bg-emerald-800 text-white" : "bg-slate-100 text-slate-700 hover:bg-slate-200"}`}>{mode}</button>
              ))}
            </div>
            <p className="mt-2 text-xs text-slate-500">Select a tool, then choose a cell. Start, goal and obstacles cannot overlap.</p>
            <div className="mt-4 grid gap-1.5" style={{ gridTemplateColumns: `repeat(${config.width}, minmax(0, 1fr))` }} role="group" aria-label={`${config.width} by ${config.height} gridworld`}>
              {Array.from({ length: config.width * config.height }, (_, state) => {
                const isWall = obstacles.has(state);
                const isGoal = state === config.goal;
                const isStart = state === config.start;
                const traceAt = activeTransition && state === activeTransition.state;
                const text = isWall ? "■" : isGoal ? "G" : isStart ? "S" : plan.policy[state] ? arrows[plan.policy[state]!] : "·";
                const isArrow = !isWall && !isGoal && !isStart && plan.policy[state] !== null;
                return <button key={state} onClick={() => editCell(state)} disabled={running} aria-label={`${cellLabel(state, config.width)}${isStart ? ", start" : ""}${isGoal ? ", terminal goal" : ""}${isWall ? ", obstacle" : ""}; value ${plan.values[state].toFixed(3)}`} aria-pressed={selectedState === state} className={`aspect-square rounded-lg border text-xl font-semibold transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-700 disabled:opacity-70 ${isWall ? "border-slate-700 bg-slate-700 text-white" : isGoal ? "border-emerald-800 bg-emerald-800 text-white" : isStart ? "border-emerald-500 bg-emerald-50 text-emerald-900" : traceAt ? "border-amber-500 bg-amber-100 text-amber-950" : selectedState === state ? "border-emerald-700 bg-emerald-50 text-slate-900" : "border-slate-200 bg-white text-slate-800 hover:bg-slate-50"}`}><span style={isArrow && !showPolicy ? { opacity: 0.12 } : undefined}>{text}</span><span className="block text-[10px] font-normal opacity-75" style={showValues ? undefined : { opacity: 0.12 }}>{plan.values[state].toFixed(2)}</span></button>;
              })}
            </div>
            <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-600"><span>S start</span><span>G terminal</span><span>■ blocked</span><span>Arrow greedy action</span><span>Number V(s)</span>
              <span className="inline-flex items-center gap-2" role="group" aria-label="Grid layer highlighting">
                <button type="button" aria-pressed={showValues} onClick={() => setShowValues((current) => !current)} className={`rounded px-1.5 py-0.5 font-medium ${showValues ? "bg-emerald-100 text-emerald-950" : "bg-slate-100"}`}>values</button>
                <button type="button" aria-pressed={showPolicy} onClick={() => setShowPolicy((current) => !current)} className={`rounded px-1.5 py-0.5 font-medium ${showPolicy ? "bg-emerald-100 text-emerald-950" : "bg-slate-100"}`}>policy arrows</button>
              </span>
            </div>
            <div className="mt-5 grid gap-4 sm:grid-cols-2">
              <label className="text-sm">Slip probability <span className="font-mono">{config.slipProbability.toFixed(2)}</span><input disabled={running} className="mt-2 block w-full accent-emerald-800" type="range" min="0" max="0.6" step="0.05" value={config.slipProbability} onChange={(event) => changeConfig((current) => ({ ...current, slipProbability: Number(event.target.value) }))} /></label>
              <label className="text-sm">Discount γ <span className="font-mono">{config.discount.toFixed(2)}</span><input disabled={running} className="mt-2 block w-full accent-emerald-800" type="range" min="0" max="1" step="0.01" value={config.discount} onChange={(event) => changeConfig((current) => ({ ...current, discount: Number(event.target.value) }))} /></label>
              <label className="text-sm">Step reward<input disabled={running} className="mt-1 block w-full rounded-lg border border-slate-300 px-3 py-2" type="number" min="-1" max="1" step="0.01" value={config.stepReward} onChange={(event) => { const value = Number(event.target.value); if (Number.isFinite(value)) changeConfig((current) => ({ ...current, stepReward: Math.max(-1, Math.min(1, value)) })); }} /></label>
              <label className="text-sm">Goal reward<input disabled={running} className="mt-1 block w-full rounded-lg border border-slate-300 px-3 py-2" type="number" min="-1" max="10" step="0.1" value={config.goalReward} onChange={(event) => { const value = Number(event.target.value); if (Number.isFinite(value)) changeConfig((current) => ({ ...current, goalReward: Math.max(-1, Math.min(10, value)) })); }} /></label>
            </div>
            <div className="mt-5 rounded-xl bg-[#f4f7f4] p-4 text-sm leading-6 text-slate-700">
              <h3 className="font-semibold text-slate-900">MDP semantics</h3>
              <p>Intended move succeeds with probability 1 − slip; the remaining probability is split equally over the other directions. Walls and boundaries leave the agent in place. Each non-goal arrival earns the step reward; entering the goal earns the goal reward once and ends the episode. Terminal value is fixed at zero.</p>
            </div>
          </section>

          <div className="space-y-5">
            <section className="rounded-2xl border border-[#d8ded8] bg-white p-5 shadow-sm sm:p-6" aria-labelledby="planning-title">
              <p className="text-xs font-semibold uppercase tracking-widest text-slate-500">02 · Planning</p>
              <h2 id="planning-title" className="mt-1 text-xl font-semibold">Value iteration</h2>
              <p className="mt-2 text-sm text-slate-600">Repeated Bellman optimality backups use the transition model above.</p>
              <div className="mt-4 overflow-x-auto rounded-xl bg-slate-950 p-4 text-base text-emerald-100"><span role="math" aria-label="Bellman optimality backup" dangerouslySetInnerHTML={{ __html: equationHtml.bellman }} /></div>
              <details className="mt-3 rounded-xl border border-slate-200 p-3">
                <summary className="cursor-pointer text-sm font-semibold">Derivation (expandable): from discounted return to the Bellman backup and the TD update</summary>
                <p className="mt-2 text-xs leading-5 text-slate-600">
                  Define the return Gₜ = rₜ + γrₜ₊₁ + γ²rₜ₊₂ + ⋯ and V(s) as its expectation when starting from s and following the best actions. Splitting off the first step, Gₜ = r + γGₜ₊₁; taking expectations over the next state gives V(s) = Σₛ′ P(s′|s,a)[r + γV(s′)] for any fixed action a, and optimizing over a yields the backup above. The backup operator is a γ-contraction in the sup norm (every value moves at most γ times as far), so repeated sweeps converge to a unique fixed point when γ&lt;1 — the displayed residual is exactly that sweep-to-sweep sup change, and γ=1 removes the contraction guarantee. Terminal transitions stop the sum: there is no Gₜ₊₁, so the target is r alone. Q-learning replaces the expectation over s′ and a′ with a single sampled transition and the max over a′ (off-policy: the target assumes greedy continuation regardless of how the action was chosen); SARSA uses the a′ actually taken next (on-policy, so its fixed point values the ε-greedy behavior policy, exploration included). That one-symbol difference — maxₐ′ versus sampled a′ — is the whole off-policy/on-policy distinction in section 03.
                </p>
              </details>
              <div className="mt-4 grid grid-cols-2 gap-3 text-sm"><div className="rounded-lg bg-slate-50 p-3">Sweeps <strong className="float-right">{plan.iterations}</strong></div><div className="rounded-lg bg-slate-50 p-3">Residual <strong className="float-right font-mono">{plan.residual.toExponential(2)}</strong></div></div>
              <p className="mt-3 text-xs text-slate-500">{plan.converged ? "Converged to the displayed tolerance." : "Iteration cap reached before the requested tolerance."} Terminal value is 0; values exclude future reward after termination.</p>
              {selectedState !== config.goal && !obstacles.has(selectedState) && <div className="mt-4 border-t border-slate-100 pt-3"><p className="text-sm font-medium">At {cellLabel(selectedState, config.width)}</p><div className="mt-2 grid grid-cols-2 gap-2">{ACTIONS.map((action) => <div key={action} className="rounded-md bg-slate-50 px-2 py-1.5 text-xs"><span className="font-semibold">{arrows[action]} {action}</span><span className="float-right">{transitionOutcomes(config, selectedState, action).map((outcome) => `${outcome.probability.toFixed(2)}→${outcome.nextState}${outcome.terminated ? "†" : ""}`).join(" · ")}</span></div>)}</div></div>}
              {obstacles.has(selectedState) && <p className="mt-4 border-t border-slate-100 pt-3 text-sm text-slate-600">{cellLabel(selectedState, config.width)} is blocked and has no agent actions.</p>}
              <p className="mt-2 text-[11px] text-slate-500">† terminal. Transition rows are aggregated by destination; reward is the configured arrival reward.</p>
            </section>

            <section className="rounded-2xl border border-[#d8ded8] bg-white p-5 shadow-sm sm:p-6" aria-labelledby="learning-title">
              <p className="text-xs font-semibold uppercase tracking-widest text-slate-500">03 · Model-free control</p>
              <h2 id="learning-title" className="mt-1 text-xl font-semibold">Learn a Q table</h2>
              <p className="mt-2 text-sm text-slate-600">Q-learning is off-policy: <span role="math" aria-label="Q-learning update" dangerouslySetInnerHTML={{ __html: equationHtml.qlearn }} /></p>
              <p className="mt-1 text-sm text-slate-600">SARSA is on-policy: <span role="math" aria-label="SARSA update" dangerouslySetInnerHTML={{ __html: equationHtml.sarsa }} /> — it uses the next action actually sampled by ε-greedy behavior.</p>
              <div className="mt-4 grid grid-cols-2 gap-3">
                <label className="text-sm">Algorithm<select disabled={running} value={algorithm} onChange={(event) => { setAlgorithm(event.target.value as Algorithm); reset(); }} className="mt-1 block w-full rounded-lg border border-slate-300 px-2 py-2"><option value="q-learning">Q-learning</option><option value="sarsa">SARSA</option></select></label>
                <label className="text-sm">Seed<input disabled={running} value={seed} onChange={(event) => { setSeed(Number(event.target.value)); reset(); }} type="number" min="0" max="2147483644" className="mt-1 block w-full rounded-lg border border-slate-300 px-2 py-2" /></label>
                <label className="text-sm">α learning rate<input disabled={running} value={alpha} onChange={(event) => { setAlpha(Number(event.target.value)); setPredictionChecked(false); }} type="number" min="0.01" max="1" step="0.01" className="mt-1 block w-full rounded-lg border border-slate-300 px-2 py-2" /></label>
                <label className="text-sm">ε exploration<input disabled={running} value={epsilon} onChange={(event) => { setEpsilon(Number(event.target.value)); setPredictionChecked(false); }} type="number" min="0" max="1" step="0.01" className="mt-1 block w-full rounded-lg border border-slate-300 px-2 py-2" /></label>
                <label className="col-span-2 text-sm">Environment interactions<input disabled={running} value={budget} onChange={(event) => { setBudget(Math.max(0, Math.min(5_000, Math.floor(Number(event.target.value) || 0)))); setPredictionChecked(false); }} type="number" min="0" max="5000" step="100" className="mt-1 block w-full rounded-lg border border-slate-300 px-2 py-2" /></label>
              </div>
              <div className="mt-4 flex flex-wrap gap-2"><button onClick={runTraining} disabled={running} className="rounded-lg bg-emerald-800 px-4 py-2.5 text-sm font-semibold text-white hover:bg-emerald-900 disabled:opacity-50">Train locally</button><button onClick={runComparison} disabled={running} className="rounded-lg border border-slate-300 px-4 py-2.5 text-sm font-semibold hover:bg-slate-50 disabled:opacity-50">Compare 4 paired seeds</button>{running && <button onClick={() => { cancelActiveRun(); setRunStatus("The dedicated worker was terminated and its result discarded."); }} className="rounded-lg border border-red-300 px-4 py-2.5 text-sm font-semibold text-red-800">Cancel run</button>}<button onClick={reset} disabled={running} className="rounded-lg border border-slate-300 px-4 py-2.5 text-sm font-semibold hover:bg-slate-50 disabled:opacity-50">Clear results</button></div>
              <p role="status" aria-live="polite" aria-busy={running} className="mt-2 text-xs text-slate-600">{runStatus || "Training and comparison run only after an explicit action."}</p>
              {computeEstimate && <div className="mt-3"><ComputeEstimateNote estimate={computeEstimate} /></div>}
              {completedRun && <><button type="button" onClick={() => void exportCompletedRun()} className="mt-3 rounded-lg border border-slate-300 px-3 py-2 text-xs font-medium hover:bg-slate-50">Export completed run JSON</button><button type="button" onClick={exportPython} className="mt-3 rounded-lg border border-slate-300 px-3 py-2 text-xs font-medium hover:bg-slate-50">Export Python</button><SaveGuestLabArtifactButton buildEnvelope={() => createRunArtifactEnvelope({ run_id: completedRun.runId, module_id: "reinforcement-learning", execution_mode: "deterministic-simulation", created_at: completedRun.createdAt, engine_id: "JavaScriptEngine", config_field: "config", provenance: { ...completedRun.provenance }, payload: completedRun.payload })} title="Reinforcement learning" /></>}
              <p className="mt-2 text-xs text-slate-500">Local worker runs are bounded to 5,000 environment interactions and 100 steps per episode so results stay responsive and within the shared event size budget. Greedy evaluation below has ε = 0 and a 100-step cap.</p>
              {error && <p role="alert" className="mt-3 rounded-lg bg-red-50 p-3 text-sm text-red-800">{error}</p>}
              {training && <div className="mt-5 border-t border-slate-100 pt-4">
                <h3 className="font-semibold">Seed {training.seed} · {training.interactions.toLocaleString()} / {training.interactionBudget.toLocaleString()} transitions</h3>
                <div className="mt-3 grid grid-cols-2 gap-2 text-sm"><div className="rounded-lg bg-slate-50 p-3">Greedy task success<strong className="float-right">{(evaluation!.taskSuccessRate * 100).toFixed(0)}%</strong></div><div className="rounded-lg bg-slate-50 p-3">Mean shaped return<strong className="float-right">{evaluation!.meanShapedReturn.toFixed(3)}</strong></div></div>
                <p className="mt-2 text-xs text-slate-500">Success is reaching the goal. Shaped return sums step and goal rewards, so the two measures are reported separately. Evaluation uses 30 episodes with no exploratory actions.</p>
                <div className="mt-4 overflow-x-auto"><table className="w-full text-sm"><caption className="mb-2 text-left font-medium">Q(s, a) at {cellLabel(selectedState, config.width)}</caption><thead><tr className="text-left text-xs text-slate-500">{ACTIONS.map((action) => <th key={action} className="pb-1 pr-3">{arrows[action]} {action}</th>)}</tr></thead><tbody><tr>{training.q[selectedState].map((value, index) => <td key={index} className="pr-3 font-mono">{value.toFixed(3)}</td>)}</tr></tbody></table></div>
                <div className="mt-4 rounded-lg bg-amber-50 p-3"><div className="flex items-center justify-between gap-2"><h3 className="text-sm font-semibold">Last episode · recorded transitions</h3><span className="text-xs text-slate-600">{currentTrace.length} steps</span></div><p className="mt-1 text-xs text-slate-600">State, action, immediate reward, cumulative return, next state and terminal flag are from the sampled environment trajectory.</p>{activeTransition ? <div className="mt-2 flex flex-wrap items-center gap-2 font-mono text-xs"><span>s={activeTransition.state}</span><span>→ {activeTransition.action}</span><span>r={activeTransition.reward.toFixed(2)}</span><span>G={activeTransition.cumulativeReturn.toFixed(2)}</span><span>→ s′={activeTransition.nextState}{activeTransition.terminated ? " terminal" : ""}</span></div> : <p className="mt-2 text-xs">No transitions in this run budget.</p>}<div className="mt-3 flex items-center gap-2"><button onClick={() => setTraceIndex((index) => Math.max(0, index - 1))} disabled={visibleTraceIndex <= 0} className="rounded border border-amber-300 px-2 py-1 text-xs disabled:opacity-40">Previous</button><span className="text-xs">{currentTrace.length ? visibleTraceIndex + 1 : 0} / {currentTrace.length}</span><button onClick={() => setTraceIndex((index) => Math.min(currentTrace.length - 1, index + 1))} disabled={visibleTraceIndex >= currentTrace.length - 1} className="rounded border border-amber-300 px-2 py-1 text-xs disabled:opacity-40">Next</button></div></div>
              </div>}
              {comparison && <div className="mt-5 border-t border-slate-100 pt-4"><h3 className="font-semibold">Paired seed comparison</h3><p className="mt-1 text-xs text-slate-600">Both algorithms receive the same transition budget per seed. Descriptive results only; four seeds do not establish general superiority.</p><div className="mt-3 overflow-x-auto"><table className="w-full text-left text-xs"><thead><tr className="border-b text-slate-500"><th className="py-2 pr-2">Algorithm</th><th className="pr-2">Seed</th><th className="pr-2">Steps</th><th className="pr-2">Greedy success</th><th>Mean return</th></tr></thead><tbody>{comparison.map((row) => <tr key={`${row.algorithm}-${row.seed}`} className="border-b border-slate-100"><td className="py-2 pr-2">{row.algorithm}</td><td className="pr-2">{row.seed}</td><td className="pr-2">{row.training.interactions}</td><td className="pr-2">{(row.evaluation.taskSuccessRate * 100).toFixed(0)}%</td><td>{row.evaluation.meanShapedReturn.toFixed(3)}</td></tr>)}</tbody></table></div></div>}
            </section>
          </div>
        </div>
        <DeepRlSection config={config} />
        <section className="mt-5 rounded-2xl border border-[#d8ded8] bg-white p-5 text-sm leading-6 text-slate-700 shadow-sm sm:p-6">
          <h2 className="text-lg font-semibold text-slate-900">Reading the experiment</h2>
          <p className="mt-2">The planner knows the transition model and computes expected returns. TD control does not consult that model to select its updates; it samples transitions and changes one state-action value at a time. α controls the update size and ε controls exploratory action selection during training. Terminal transitions use target <span className="font-mono">r</span>, with no bootstrap term.</p>
          <p className="mt-2">The environment, algorithms and visualized policy are deterministic for a fixed configuration and seed. Changing slip probability creates a stochastic MDP, but its sampled episode remains reproducible. Reset clears learned results; editing MDP parameters invalidates results automatically.</p>
          <p className="mt-3 text-xs text-slate-500">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the main tabular lesson: KaTeX Bellman/TD formulas, success-band prediction, step strip, expandable return-to-backup derivation, grid layer highlighting, Python value-iteration recompute export) · live computation uses only the current browser page.</p>
          <nav className="mt-4 border-t border-slate-200 pt-4" aria-label="Next concept">
            <h3 className="font-semibold text-slate-900">Next concept</h3>
            <p className="mt-1"><a href="/labs/agents" className="font-medium text-emerald-900 underline underline-offset-2">Next: agents that act with tools</a> — tabular TD control picks actions from a learned table; the agent lab runs a bounded workflow that goes beyond one-step action selection.</p>
          </nav>
        </section>
      </div>
    </main>
  );
}
