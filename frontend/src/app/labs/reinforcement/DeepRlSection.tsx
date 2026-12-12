"use client";

import { useState } from "react";
import { evaluateGreedy, trainTd, type GridConfig } from "@/lib/rl/gridworld";
import { trainDqn, trainPolicyGradient } from "@/lib/rl/deep-rl";

function SuccessChart({ series, label }: { series: Array<{ label: string; color: string; points: Array<[number, number]> }>; label: string }) {
  const width = 560;
  const height = 180;
  const margins = { left: 40, right: 12, top: 10, bottom: 24 };
  const maxX = Math.max(1, ...series.flatMap((s) => s.points.map(([x]) => x)));
  const px = (x: number) => margins.left + (x / maxX) * (width - margins.left - margins.right);
  const py = (rate: number) => margins.top + (1 - rate) * (height - margins.top - margins.bottom);
  return (
    <figure aria-label={label}>
      <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-label={label}>
        <rect width={width} height={height} fill="var(--background)" />
        {[0, 0.5, 1].map((tick) => (
          <g key={tick}>
            <line x1={margins.left} x2={width - margins.right} y1={py(tick)} y2={py(tick)} stroke="currentColor" strokeOpacity="0.12" />
            <text x={margins.left - 6} y={py(tick) + 3} textAnchor="end" fontSize="10" className="fill-muted-foreground">{Math.round(tick * 100)}%</text>
          </g>
        ))}
        <text x={margins.left} y={height - 6} fontSize="10" className="fill-muted-foreground">start</text>
        <text x={width - margins.right} y={height - 6} textAnchor="end" fontSize="10" className="fill-muted-foreground">{maxX.toLocaleString()} interactions</text>
        {series.map((entry) => (
          <polyline
            key={entry.label}
            points={entry.points.map(([x, y]) => `${px(x).toFixed(1)},${py(y).toFixed(1)}`).join(" ")}
            fill="none"
            stroke={entry.color}
            strokeWidth="2"
          />
        ))}
      </svg>
      <figcaption className="mt-1 flex flex-wrap gap-4 text-xs text-muted-foreground">
        {series.map((entry) => (
          <span key={entry.label}><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: entry.color }} />{entry.label}</span>
        ))}
      </figcaption>
    </figure>
  );
}

type RunState = "" | "dqn" | "pg" | "tabular";

export function DeepRlSection({ config }: { config: GridConfig }) {
  const [running, setRunning] = useState<RunState>("");
  const [error, setError] = useState("");
  const [dqnCurve, setDqnCurve] = useState<Array<[number, number]>>([]);
  const [pgCurve, setPgCurve] = useState<Array<[number, number]>>([]);
  const [summary, setSummary] = useState<{
    dqn?: { initial: number; final: number; syncs: number; replay: number };
    pg?: { initial: number; final: number };
    tabular?: { final: number; meanReturn: number };
  } | null>(null);

  const runTabular = async () => {
    if (running) return;
    setRunning("tabular");
    setError("");
    await new Promise((resolve) => setTimeout(resolve, 0));
    try {
      const training = trainTd(config, "q-learning", { seed: 42, interactionBudget: 4000, alpha: 0.2, epsilon: 0.1 });
      const evaluation = evaluateGreedy(config, training.q, { episodes: 20, seed: 100042 });
      setSummary((current) => ({
        ...current,
        tabular: { final: evaluation.taskSuccessRate, meanReturn: evaluation.meanShapedReturn },
      }));
    } catch (runError) {
      setError(runError instanceof Error ? runError.message : "Tabular baseline failed.");
    } finally {
      setRunning("");
    }
  };

  const runDqn = async () => {
    if (running) return;
    setRunning("dqn");
    setError("");
    await new Promise((resolve) => setTimeout(resolve, 0));
    try {
      const result = trainDqn(config, { steps: 4000, hiddenUnits: 32, seed: 42 });
      setDqnCurve(result.curve.map((p) => [p.step, p.taskSuccessRate]));
      setSummary((current) => ({
        ...current,
        dqn: {
          initial: result.initialEvaluation.taskSuccessRate,
          final: result.finalEvaluation.taskSuccessRate,
          syncs: result.targetSyncs,
          replay: result.replaySize,
        },
      }));
    } catch (runError) {
      setError(runError instanceof Error ? runError.message : "DQN run failed.");
    } finally {
      setRunning("");
    }
  };

  const runPg = async () => {
    if (running) return;
    setRunning("pg");
    setError("");
    await new Promise((resolve) => setTimeout(resolve, 0));
    try {
      const result = trainPolicyGradient(config, { batches: 25, batchSteps: 512, epochsPerBatch: 4, learningRate: 0.1, seed: 42 });
      setPgCurve(result.curve.map((p) => [p.stepsSeen, p.taskSuccessRate]));
      setSummary((current) => ({
        ...current,
        pg: {
          initial: result.initialEvaluation.taskSuccessRate,
          final: result.finalEvaluation.taskSuccessRate,
        },
      }));
    } catch (runError) {
      setError(runError instanceof Error ? runError.message : "Policy-gradient run failed.");
    } finally {
      setRunning("");
    }
  };

  const series = [
    ...(dqnCurve.length > 1 ? [{ label: "DQN (replay + target net)", color: "#2563eb", points: dqnCurve }] : []),
    ...(pgCurve.length > 1 ? [{ label: "PPO-style clipped PG (tabular prefs)", color: "#d97706", points: pgCurve }] : []),
  ];

  return (
    <section aria-labelledby="deep-rl-title" className="mt-5 rounded-2xl border border-border bg-card p-5 text-sm leading-6 sm:p-6">
      <h2 id="deep-rl-title" className="text-lg font-semibold">Deep RL on this gridworld · DQN and PPO-style policy gradient</h2>
      <p className="mt-2 max-w-3xl text-muted-foreground">
        Same environment, same interaction budget (4,000 steps), same evaluation protocol (20 greedy episodes, no exploration) for all three learners. DQN approximates Q with a one-hot→hidden→Q network trained from a replay buffer with a periodically synced target network; the policy-gradient learner keeps tabular softmax preferences and ascends a clipped surrogate (PPO-style) against a value baseline. The tabular Q-learning baseline is included because on a tiny grid it is honestly hard to beat — function approximation earns its keep at scales this fixture does not reach, and the comparison below says so with numbers.
      </p>
      <div className="mt-3 flex flex-wrap gap-2">
        <button type="button" onClick={() => void runDqn()} disabled={running !== ""} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">
          {running === "dqn" ? "Training DQN…" : "Run DQN (4,000 steps)"}
        </button>
        <button type="button" onClick={() => void runPg()} disabled={running !== ""} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">
          {running === "pg" ? "Training PG…" : "Run PPO-style PG (25 batches)"}
        </button>
        <button type="button" onClick={() => void runTabular()} disabled={running !== ""} className="rounded-lg border border-border px-3 py-2 text-sm disabled:opacity-40">
          {running === "tabular" ? "Training tabular…" : "Run tabular Q-learning baseline"}
        </button>
      </div>
      {error && <p className="mt-2 rounded border border-destructive/40 px-3 py-2 text-destructive" role="alert">{error}</p>}

      {series.length > 0 && (
        <div className="mt-4">
          <SuccessChart series={series} label="Greedy task success rate versus environment interactions for the deep-RL learners on the current grid" />
        </div>
      )}

      {summary && (
        <dl className="mt-4 grid gap-2 sm:grid-cols-3" role="status">
          {summary.dqn && (
            <div className="rounded-lg border border-border bg-background p-3">
              <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">DQN greedy success</dt>
              <dd className="mt-1 font-mono text-base">{(summary.dqn.initial * 100).toFixed(0)}% → {(summary.dqn.final * 100).toFixed(0)}%</dd>
              <dd className="text-[11px] text-muted-foreground">{summary.dqn.syncs} target syncs · replay {summary.dqn.replay.toLocaleString()}</dd>
            </div>
          )}
          {summary.pg && (
            <div className="rounded-lg border border-border bg-background p-3">
              <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">PPO-style greedy success</dt>
              <dd className="mt-1 font-mono text-base">{(summary.pg.initial * 100).toFixed(0)}% → {(summary.pg.final * 100).toFixed(0)}%</dd>
              <dd className="text-[11px] text-muted-foreground">argmax of learned preferences, evaluated greedily</dd>
            </div>
          )}
          {summary.tabular && (
            <div className="rounded-lg border border-border bg-background p-3">
              <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Tabular Q-learning success</dt>
              <dd className="mt-1 font-mono text-base">{(summary.tabular.final * 100).toFixed(0)}% · return {summary.tabular.meanReturn.toFixed(2)}</dd>
              <dd className="text-[11px] text-muted-foreground">same 4,000-step budget, α=0.2, ε=0.1</dd>
            </div>
          )}
        </dl>
      )}
      <p className="mt-3 text-xs leading-5 text-muted-foreground">
        Deterministic per seed on this fixture (default grid is slip-free). Add slip probability in the MDP editor above and re-run: stochastic transitions change sample efficiency for all three, and no single-seed ranking here establishes general superiority — the paired-seed comparison above makes the same point for tabular methods.
      </p>
    </section>
  );
}
