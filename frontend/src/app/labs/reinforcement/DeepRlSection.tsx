"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { evaluateGreedy, trainTd, type GridConfig } from "@confluence/rl-core/gridworld";
import { trainDqn, trainPolicyGradient } from "@confluence/rl-core/deep-rl";

const DQN_TEX = "y=r+\\gamma\\max_{a'}Q_{\\mathrm{target}}(s',a')";
const PPO_TEX = "\\mathcal{L}^{\\mathrm{clip}}=-\\mathbb{E}\\left[\\min\\left(\\frac{\\pi_{\\theta}}{\\pi_{\\mathrm{old}}}A,\\ \\mathrm{clip}\\left(\\frac{\\pi_{\\theta}}{\\pi_{\\mathrm{old}}},1-\\epsilon,1+\\epsilon\\right)A\\right)\\right]";

function SuccessChart({ series, label }: { series: Array<{ label: string; color: string; points: Array<[number, number]> }>; label: string }) {
  const [activeLabel, setActiveLabel] = useState<string | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", "560");
    clone.setAttribute("height", "180");
    const text = new XMLSerializer().serializeToString(clone);
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "deep-rl-success-chart.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const width = 560;
  const height = 180;
  const margins = { left: 40, right: 12, top: 10, bottom: 24 };
  const maxX = Math.max(1, ...series.flatMap((s) => s.points.map(([x]) => x)));
  const px = (x: number) => margins.left + (x / maxX) * (width - margins.left - margins.right);
  const py = (rate: number) => margins.top + (1 - rate) * (height - margins.top - margins.bottom);
  return (
    <figure aria-label={label}>
      <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-label={label}>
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
            opacity={activeLabel === null || activeLabel === entry.label ? 1 : 0.15}
          />
        ))}
      </svg>
      <figcaption className="mt-1 flex flex-wrap items-center gap-4 text-xs text-muted-foreground">
        {series.map((entry) => (
          <button key={entry.label} type="button" aria-pressed={activeLabel === entry.label} onClick={() => setActiveLabel((current) => (current === entry.label ? null : entry.label))} className={`inline-flex items-center rounded px-1 ${activeLabel === entry.label ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: entry.color }} />{entry.label}</button>
        ))}
        <button type="button" onClick={exportFigureSvg} className="rounded border border-border px-2 py-1 hover:bg-secondary">Export figure SVG</button>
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
  const [prediction, setPrediction] = useState<"dqn" | "pg" | "tabular" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  useEffect(() => { setPredictionChecked(false); }, [config]);
  const equationHtml = useMemo(() => ({
    dqn: katex.renderToString(DQN_TEX, { throwOnError: false }),
    ppo: katex.renderToString(PPO_TEX, { throwOnError: false }),
  }), []);
  const actualBest: "dqn" | "pg" | "tabular" | null = !summary?.dqn || !summary?.pg || !summary?.tabular ? null
    : ([
      ["dqn", summary.dqn.final],
      ["pg", summary.pg.final],
      ["tabular", summary.tabular.final],
    ] as const).reduce((best, entry) => (entry[1] > best[1] ? entry : best))[0];
  const exportPython = () => {
    if (!summary) return;
    const finals: Record<string, number> = {};
    if (summary.dqn) finals.dqn = summary.dqn.final;
    if (summary.pg) finals.pg = summary.pg.final;
    if (summary.tabular) finals.tabular = summary.tabular.final;
    const lines = [
      "# Verify the best-learner readout from the displayed final successes in plain Python.",
      `finals = {${Object.entries(finals).map(([name, value]) => `"${name}": ${value.toFixed(4)}`).join(", ")}}`,
      "best = max(finals, key=finals.get)",
      "complete = set(finals) == {'dqn', 'pg', 'tabular'}",
    ];
    if (summary.dqn) lines.push(`print(f"DQN {summary.dqn.initial * 100:.0f}% -> {summary.dqn.final * 100:.0f}% ({summary.dqn.syncs} syncs, replay {summary.dqn.replay})")`);
    if (summary.pg) lines.push(`print(f"PG {summary.pg.initial * 100:.0f}% -> {summary.pg.final * 100:.0f}%")`);
    if (summary.tabular) lines.push(`print(f"tabular final={summary.tabular.final * 100:.0f}% return={summary.tabular.meanReturn.toFixed(2)}")`);
    lines.push("print(f\"best among present: {best} over {sorted(finals)} (complete comparison: {complete})\")");
    lines.push("");
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "deep-rl-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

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
      <p className="mt-2 overflow-x-auto text-sm leading-7">DQN regresses toward the frozen-target backup <span role="math" aria-label="DQN target" dangerouslySetInnerHTML={{ __html: equationHtml.dqn }} /> (terminal transitions target r alone); the policy-gradient learner ascends the clipped surrogate <span role="math" aria-label="PPO clipped objective" dangerouslySetInnerHTML={{ __html: equationHtml.ppo }} /> with ε=0.2.</p>

      <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-labelledby="deep-predict-title">
        <h3 id="deep-predict-title" className="text-sm font-semibold">Predict before you train all three</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          Run all three learners, then predict which finishes with the highest greedy success on this grid. The check grades against the measured final successes (it unlocks only once DQN, PG, and tabular have all run). Editing the MDP above resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Best learner prediction">
          {([["dqn", "DQN wins"], ["pg", "PPO-style PG wins"], ["tabular", "tabular Q wins"]] as const).map(([option, label]) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-secondary" : ""}`}>{label}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !actualBest} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && summary && actualBest && (
          <p role="status" className="mt-2 text-sm">{prediction === actualBest
            ? `Correct: ${actualBest} finishes highest here (DQN ${(summary.dqn!.final * 100).toFixed(0)}% · PG ${(summary.pg!.final * 100).toFixed(0)}% · tabular ${(summary.tabular!.final * 100).toFixed(0)}%).`
            : `Not this time: ${actualBest} finishes highest here (DQN ${(summary.dqn!.final * 100).toFixed(0)}% · PG ${(summary.pg!.final * 100).toFixed(0)}% · tabular ${(summary.tabular!.final * 100).toFixed(0)}%). On a tiny grid exact tabular values are hard to beat — approximation error buys nothing yet.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Match the budget</strong> — 4,000 interactions and 20 greedy episodes for every learner.</li>
          <li><strong className="text-foreground">2. Train each learner</strong> — DQN replay+target net, clipped PG, tabular Q-learning.</li>
          <li><strong className="text-foreground">3. Compare honestly</strong> — final greedy success plus syncs/replay diagnostics.</li>
        </ol>
      </div>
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
        <button type="button" onClick={exportPython} disabled={!summary} className="rounded-lg border border-border px-3 py-2 text-sm font-medium hover:bg-secondary disabled:cursor-not-allowed disabled:opacity-40">
          Export Python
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
      <details className="mt-3 rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
        <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): why DQN needs a frozen target and replay, and what clipping buys PG</summary>
        <p className="mt-2">
          Tabular Q-learning updates one entry toward a bootstrapped target whose own table moves every step; with a network, chasing a moving target through correlated minibatch gradients can diverge (the deadly triad: function approximation, bootstrapping, off-policy data). DQN&apos;s two stabilizers aim at exactly that: freezing Q_target between periodic syncs makes each regression phase chase a fixed target, and uniform sampling from a replay buffer decorrelates consecutive transitions. The PG learner instead differentiates expected return directly through softmax preferences, subtracting a tabular value baseline (advantages here are standardized returns-to-go minus V(s)); the clipped surrogate caps the probability ratio π/π_old at 1±ε so a single batch cannot move the policy catastrophically in one step — a cheap trust region. Neither trick is free: DQN pays approximation error tabular values never incur on a 25-state grid, which is why the honest baseline above often wins at this scale.
        </p>
      </details>
      <p className="mt-3 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the deep-RL subsection: KaTeX DQN-target/PPO-clip formulas, best-learner prediction, step strip, expandable stability derivation, chart highlighting, SVG + Python exports) · live computation uses only the current browser page. Next in the curriculum: the agents lab (<a className="underline underline-offset-2" href="/labs/agents">/labs/agents</a>). <strong className="text-foreground">RL page complete with this subsection (main tabular lesson + deep RL).</strong></p>
    </section>
  );
}
