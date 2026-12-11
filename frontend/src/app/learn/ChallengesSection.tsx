"use client";

import { useEffect, useMemo, useState } from "react";
import {
  evaluateRetrievalChallenge,
  gradeGradientChallenge,
  gradeThresholdChallenge,
  passingThresholdRange,
  readChallengeProgress,
  recordChallengePass,
  type ChallengeProgressRecord,
} from "@/lib/learn/challenges.mjs";

type GradeMessage = { pass: boolean; message: string } | null;

function ChallengeCard({
  id,
  title,
  intro,
  completed,
  children,
}: {
  id: string;
  title: string;
  intro: string;
  completed: boolean;
  children: React.ReactNode;
}) {
  return (
    <article className="rounded-xl border border-border bg-card p-4 md:p-5" aria-labelledby={`challenge-${id}-title`}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <h3 id={`challenge-${id}-title`} className="font-semibold">{title}</h3>
        {completed && <span className="rounded-full border border-emerald-700/40 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-semibold text-emerald-800 dark:text-emerald-300">completed</span>}
      </div>
      <p className="mt-1 text-sm leading-6 text-muted-foreground">{intro}</p>
      <div className="mt-3">{children}</div>
    </article>
  );
}

export function ChallengesSection() {
  const [progress, setProgress] = useState<ChallengeProgressRecord>({ version: 1, completed: {} });
  const [threshold, setThreshold] = useState(0.5);
  const [thresholdGrade, setThresholdGrade] = useState<GradeMessage>(null);
  const [showThresholdSolution, setShowThresholdSolution] = useState(false);
  const [topK, setTopK] = useState(4);
  const [budget, setBudget] = useState(1200);
  const [compress, setCompress] = useState(true);
  const [retrievalGrade, setRetrievalGrade] = useState<(GradeMessage & { detail?: string }) | null>(null);
  const [depth, setDepth] = useState(20);
  const [gain, setGain] = useState(1.2);
  const [regime, setRegime] = useState("exploding");
  const [clip, setClip] = useState<string>("1");
  const [gradientGrade, setGradientGrade] = useState<GradeMessage>(null);
  const [showGradientSolution, setShowGradientSolution] = useState(false);

  useEffect(() => {
    try {
      setProgress(readChallengeProgress(window.localStorage));
    } catch {
      // Storage unavailable: grades still compute in memory.
    }
  }, []);

  const passRange = useMemo(() => passingThresholdRange(), []);
  const factor = gain ** depth;

  const record = (id: string, passed: boolean) => {
    if (!passed) return;
    try {
      setProgress(recordChallengePass(window.localStorage, id, true));
    } catch {
      setProgress((current) => ({ version: 1, completed: { ...current.completed, [id]: true } as Record<string, true> }));
    }
  };

  const checkThreshold = () => {
    const grade = gradeThresholdChallenge(threshold);
    setThresholdGrade(grade);
    record("imbalanced-threshold", grade.pass);
  };

  const checkRetrieval = () => {
    const outcome = evaluateRetrievalChallenge({ topK, budget, compress });
    setRetrievalGrade({
      pass: outcome.pass,
      message: outcome.message,
      detail: `Documents in context: [${outcome.documentsInContext.join(", ")}] · used ${outcome.usedTokens}/${budget} tokens · compression ${compress ? "on" : "off"}`,
    });
    record("retrieval-budget", outcome.pass);
  };

  const checkGradient = () => {
    const grade = gradeGradientChallenge({ depth, gain, regime, clip: clip === "none" ? null : Number(clip) });
    setGradientGrade(grade);
    record("gradient-regime", grade.pass);
  };

  return (
    <section aria-labelledby="challenges-title" className="space-y-4">
      <div>
        <p className="text-xs font-semibold uppercase tracking-[0.16em] text-muted-foreground">Graded challenges · §7.5</p>
        <h2 id="challenges-title" className="mt-1 text-2xl font-semibold tracking-tight">Prove it on computed evidence</h2>
        <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
          Three challenges graded by recomputation, not by claimed numbers: every check re-runs the fixture math and reports the measured metrics. Passing records completion locally; hints and solutions never change the underlying data.
        </p>
      </div>

      <div className="grid gap-4 lg:grid-cols-1">
        <ChallengeCard
          id="imbalanced-threshold"
          title="1 · Meet recall and precision on imbalanced data"
          intro="A seeded fraud-like fixture (400 scores, 10% positives). Accuracy is the trap: pick a threshold with recall ≥ 75% AND precision ≥ 30% computed on all 400 rows."
          completed={Boolean(progress.completed["imbalanced-threshold"])}
        >
          <label className="block max-w-sm text-sm">
            <span className="flex justify-between gap-3 text-muted-foreground"><span>Decision threshold</span><output className="font-mono">{threshold.toFixed(2)}</output></span>
            <input aria-label="Challenge threshold" type="range" min={0.05} max={0.9} step={0.01} value={threshold} onChange={(event) => { setThreshold(Number(event.target.value)); setThresholdGrade(null); }} className="mt-2 w-full accent-blue-600" />
          </label>
          <div className="mt-3 flex flex-wrap gap-2">
            <button type="button" onClick={checkThreshold} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background">Check threshold</button>
            <button type="button" onClick={() => setShowThresholdSolution((v) => !v)} aria-expanded={showThresholdSolution} className="rounded-md border border-border px-3 py-2 text-sm hover:bg-secondary">
              {showThresholdSolution ? "Hide solution range" : "Show solution range"}
            </button>
          </div>
          {thresholdGrade && <p className={`mt-3 rounded-md border p-3 text-sm ${thresholdGrade.pass ? "border-emerald-700/40 bg-emerald-500/10" : "border-border bg-background"}`} role="status">{thresholdGrade.message}</p>}
          {showThresholdSolution && passRange && <p className="mt-2 text-xs text-muted-foreground">Passing thresholds on this fixture: {passRange.min.toFixed(2)}–{passRange.max.toFixed(2)} ({passRange.count} grid points at 0.01 steps). No single “best” threshold exists — the criteria define a band.</p>}
        </ChallengeCard>

        <ChallengeCard
          id="retrieval-budget"
          title="2 · Improve retrieval within a token budget"
          intro="The split-evidence query needs three documents for full recall. Choose top-k and a context budget (compression on = extractive sentences only) so recall@k ≥ 66% AND at least 2 relevant documents actually fit inside the assembled context."
          completed={Boolean(progress.completed["retrieval-budget"])}
        >
          <div className="flex flex-wrap items-end gap-4">
            <label className="text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Top-k</span><output className="font-mono">{topK}</output></span>
              <input aria-label="Challenge top-k" type="range" min={1} max={6} step={1} value={topK} onChange={(event) => { setTopK(Number(event.target.value)); setRetrievalGrade(null); }} className="mt-2 w-36 accent-blue-600" />
            </label>
            <label className="text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Token budget</span><output className="font-mono">{budget}</output></span>
              <input aria-label="Challenge token budget" type="range" min={200} max={2400} step={100} value={budget} onChange={(event) => { setBudget(Number(event.target.value)); setRetrievalGrade(null); }} className="mt-2 w-44 accent-blue-600" />
            </label>
            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={compress} onChange={(event) => { setCompress(event.target.checked); setRetrievalGrade(null); }} className="accent-blue-600" />
              Extractive compression
            </label>
            <button type="button" onClick={checkRetrieval} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background">Check retrieval</button>
          </div>
          {retrievalGrade && (
            <div className={`mt-3 rounded-md border p-3 text-sm ${retrievalGrade.pass ? "border-emerald-700/40 bg-emerald-500/10" : "border-border bg-background"}`} role="status">
              <p>{retrievalGrade.message}</p>
              {retrievalGrade.detail && <p className="mt-1 text-xs text-muted-foreground">{retrievalGrade.detail}</p>}
            </div>
          )}
          <p className="mt-2 text-xs text-muted-foreground">Recall alone is not enough: evidence must fit the assembled context. k=4 with a 1200-token compressed context is one passing configuration — there are others.</p>
        </ChallengeCard>

        <ChallengeCard
          id="gradient-regime"
          title="3 · Diagnose the gradient regime and bound it"
          intro="A plain stack multiplies gradients by the per-layer gain g at every layer: factor = g^depth. Classify the regime (vanishing < 0.01, stable between, exploding > 100) and choose a clipping bound that keeps the effective step ≤ 1 when exploding."
          completed={Boolean(progress.completed["gradient-regime"])}
        >
          <div className="flex flex-wrap items-end gap-4">
            <label className="text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Depth</span><output className="font-mono">{depth}</output></span>
              <input aria-label="Gradient challenge depth" type="range" min={1} max={40} step={1} value={depth} onChange={(event) => { setDepth(Number(event.target.value)); setGradientGrade(null); }} className="mt-2 w-36 accent-blue-600" />
            </label>
            <label className="text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Per-layer gain g</span><output className="font-mono">{gain.toFixed(2)}</output></span>
              <input aria-label="Gradient challenge gain" type="range" min={0.5} max={1.5} step={0.05} value={gain} onChange={(event) => { setGain(Number(event.target.value)); setGradientGrade(null); }} className="mt-2 w-44 accent-blue-600" />
            </label>
            <label className="text-sm">
              <span className="text-muted-foreground">Your regime call</span>
              <select aria-label="Gradient regime" value={regime} onChange={(event) => { setRegime(event.target.value); setGradientGrade(null); }} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
                <option value="vanishing">vanishing (&lt;0.01)</option>
                <option value="stable">stable</option>
                <option value="exploding">exploding (&gt;100)</option>
              </select>
            </label>
            <label className="text-sm">
              <span className="text-muted-foreground">Clip bound</span>
              <select aria-label="Gradient clip bound" value={clip} onChange={(event) => { setClip(event.target.value); setGradientGrade(null); }} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
                <option value="none">none</option>
                <option value="0.1">0.1</option>
                <option value="1">1</option>
                <option value="10">10</option>
              </select>
            </label>
          </div>
          <p className="mt-2 font-mono text-xs text-muted-foreground" role="status">factor = {gain.toFixed(2)}^{depth} = {factor.toExponential(2)} (compute it yourself before checking)</p>
          <div className="mt-3 flex flex-wrap gap-2">
            <button type="button" onClick={checkGradient} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background">Check diagnosis</button>
            <button type="button" onClick={() => setShowGradientSolution((v) => !v)} aria-expanded={showGradientSolution} className="rounded-md border border-border px-3 py-2 text-sm hover:bg-secondary">
              {showGradientSolution ? "Hide hint" : "Show hint"}
            </button>
          </div>
          {gradientGrade && <p className={`mt-3 rounded-md border p-3 text-sm ${gradientGrade.pass ? "border-emerald-700/40 bg-emerald-500/10" : "border-border bg-background"}`} role="status">{gradientGrade.message}</p>}
          {showGradientSolution && <p className="mt-2 text-xs text-muted-foreground">Hint: take logs — depth × log(g) decides the regime. g &lt; 1 shrinks geometrically (vanishing with depth); g &gt; 1 grows (exploding); only g ≈ 1 stays stable. Clipping bounds magnitude but cannot fix vanishing — residual paths exist for that (ResNet page).</p>}
        </ChallengeCard>
      </div>
    </section>
  );
}
