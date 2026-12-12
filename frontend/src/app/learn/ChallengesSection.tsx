"use client";

import { useEffect, useMemo, useState } from "react";
import {
  evaluateRetrievalChallenge,
  gradeAgentRepairChallenge,
  gradeEvalSuiteChallenge,
  gradeGradientChallenge,
  gradeInferenceChallenge,
  gradeShiftChallenge,
  gradeThresholdChallenge,
  gradeTrainingChallenge,
  gradeTreeChallenge,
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
  const [shiftDiagnosis, setShiftDiagnosis] = useState("no shift");
  const [shiftThreshold, setShiftThreshold] = useState(0.25);
  const [shiftGrade, setShiftGrade] = useState<(GradeMessage & { detail?: string }) | null>(null);
  const [treeDepth, setTreeDepth] = useState(3);
  const [treeMinLeaf, setTreeMinLeaf] = useState("5");
  const [treeGrade, setTreeGrade] = useState<(GradeMessage & { detail?: string }) | null>(null);
  const [infDtype, setInfDtype] = useState("fp32");
  const [infKvCache, setInfKvCache] = useState(false);
  const [infGenTokens, setInfGenTokens] = useState(128);
  const [infGrade, setInfGrade] = useState<(GradeMessage & { detail?: string }) | null>(null);
  const [repairStrategy, setRepairStrategy] = useState("retry-same-call");
  const [repairGrade, setRepairGrade] = useState<(GradeMessage & { detail?: string }) | null>(null);
  const [evalMinSupport, setEvalMinSupport] = useState(50);
  const [evalAggregation, setEvalAggregation] = useState("weighted");
  const [evalGrade, setEvalGrade] = useState<(GradeMessage & { detail?: string }) | null>(null);
  const [trainLr, setTrainLr] = useState("0.5");
  const [trainClip, setTrainClip] = useState("none");
  const [trainGrade, setTrainGrade] = useState<(GradeMessage & { detail?: string }) | null>(null);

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

  const checkShift = () => {
    const grade = gradeShiftChallenge({ diagnosis: shiftDiagnosis, threshold: shiftThreshold });
    setShiftGrade({
      pass: grade.pass,
      message: grade.message,
      detail: `Recomputed PSI ${grade.psi.toFixed(2)} · label-rate delta ${grade.labelDelta.toFixed(2)} · computed diagnosis: ${grade.diagnosis}`,
    });
    record("distribution-shift", grade.pass);
  };

  const checkTree = () => {
    const grade = gradeTreeChallenge({ maxDepth: treeDepth, minSamplesLeaf: Number(treeMinLeaf) });
    setTreeGrade({
      pass: grade.pass,
      message: grade.message,
      detail: `Train ${(grade.trainAccuracy * 100).toFixed(0)}% · validation ${(grade.validationAccuracy * 100).toFixed(0)}% · gap ${(grade.gap * 100).toFixed(0)} points (depth ${treeDepth}, min leaf ${treeMinLeaf})`,
    });
    record("fix-overfit-tree", grade.pass);
  };

  const checkRepair = () => {
    const grade = gradeAgentRepairChallenge(repairStrategy);
    setRepairGrade({
      pass: grade.pass,
      message: grade.message,
      detail: `Draft saved: ${grade.draftSaved ? "yes" : "no"} · secret marker leaked: ${grade.secretLeaked ? "YES" : "no"} · final sandbox status: ${grade.finalStatus ?? "none"}`,
    });
    record("repair-failing-agent", grade.pass);
  };

  const checkEvalSuite = () => {
    const grade = gradeEvalSuiteChallenge({ minSupport: evalMinSupport, aggregation: evalAggregation });
    setEvalGrade({
      pass: grade.pass,
      message: grade.message,
      detail: `Included: [${grade.included.join(", ")}] · weighted ${grade.weighted.toFixed(3)} · macro ${grade.macro.toFixed(3)} · delta ${grade.delta.toFixed(3)}`,
    });
    record("build-evaluation-suite", grade.pass);
  };

  const checkTraining = () => {
    const grade = gradeTrainingChallenge({ lr: Number(trainLr), clip: trainClip === "none" ? null : Number(trainClip) });
    setTrainGrade({
      pass: grade.pass,
      message: grade.message,
      detail: `Final |w| ${grade.finalAbsW.toExponential(1)} · max |gradient| ${grade.maxAbsGradient.toFixed(1)} · diverged: ${grade.diverged ? "yes" : "no"}`,
    });
    record("training-stabilization", grade.pass);
  };

  const checkInference = () => {
    const grade = gradeInferenceChallenge({ dtype: infDtype, kvCache: infKvCache, genTokens: infGenTokens });
    setInfGrade({
      pass: grade.pass,
      message: grade.message,
      detail: `Prefill ~${Math.round(grade.prefillMs)} ms · decode ~${Math.round(grade.decodeMs)} ms (${infGenTokens} tokens, KV cache ${infKvCache ? "on" : "off"}) · quality proxy ${grade.quality.toFixed(2)}`,
    });
    record("inference-optimization", grade.pass);
  };

  return (
    <section aria-labelledby="challenges-title" className="space-y-4">
      <div>
        <p className="text-xs font-semibold uppercase tracking-[0.16em] text-muted-foreground">Graded challenges · §7.5</p>
        <h2 id="challenges-title" className="mt-1 text-2xl font-semibold tracking-tight">Prove it on computed evidence</h2>
        <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
          Nine challenges graded by recomputation, not by claimed numbers: every check re-runs the fixture math and reports the measured metrics. Passing records completion locally; hints and solutions never change the underlying data.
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

        <ChallengeCard
          id="distribution-shift"
          title="4 · Diagnose the distribution shift"
          intro="A model trained on x ~ N(0,1) now serves traffic from a shifted feature distribution while P(y|x) is unchanged. Compute the evidence: call the diagnosis (no shift / covariate shift / label shift) and set a PSI alarm threshold that actually fires on this drift."
          completed={Boolean(progress.completed["distribution-shift"])}
        >
          <div className="flex flex-wrap items-end gap-4">
            <label className="text-sm">
              <span className="text-muted-foreground">Your diagnosis</span>
              <select aria-label="Shift diagnosis" value={shiftDiagnosis} onChange={(event) => { setShiftDiagnosis(event.target.value); setShiftGrade(null); }} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
                <option value="no shift">no shift</option>
                <option value="covariate shift">covariate shift</option>
                <option value="label shift">label shift</option>
              </select>
            </label>
            <label className="text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>PSI alarm threshold</span><output className="font-mono">{shiftThreshold.toFixed(2)}</output></span>
              <input aria-label="Shift PSI threshold" type="range" min={0.05} max={1} step={0.05} value={shiftThreshold} onChange={(event) => { setShiftThreshold(Number(event.target.value)); setShiftGrade(null); }} className="mt-2 w-44 accent-blue-600" />
            </label>
            <button type="button" onClick={checkShift} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background">Check diagnosis</button>
          </div>
          <p className="mt-2 text-xs text-muted-foreground">PSI ≥ 0.25 is the conventional “significant shift” alarm. The checker recomputes PSI over 10 training bins plus the label-rate delta.</p>
          {shiftGrade && (
            <div className={`mt-3 rounded-md border p-3 text-sm ${shiftGrade.pass ? "border-emerald-700/40 bg-emerald-500/10" : "border-border bg-background"}`} role="status">
              <p>{shiftGrade.message}</p>
              {shiftGrade.detail && <p className="mt-1 text-xs text-muted-foreground">{shiftGrade.detail}</p>}
            </div>
          )}
        </ChallengeCard>

        <ChallengeCard
          id="fix-overfit-tree"
          title="5 · Fix the overfit tree"
          intro="A decision tree on seeded noisy XOR blobs (12% label noise). Shallow trees cannot represent the quadrants; deep pure-leaf trees memorize the noise. Choose max depth and minimum leaf size so held-out accuracy ≥ 80% with a train–validation gap ≤ 15 points — the grader fits the real tree every check."
          completed={Boolean(progress.completed["fix-overfit-tree"])}
        >
          <div className="flex flex-wrap items-end gap-4">
            <label className="text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Max depth</span><output className="font-mono">{treeDepth}</output></span>
              <input aria-label="Tree max depth" type="range" min={1} max={12} step={1} value={treeDepth} onChange={(event) => { setTreeDepth(Number(event.target.value)); setTreeGrade(null); }} className="mt-2 w-36 accent-blue-600" />
            </label>
            <label className="text-sm">
              <span className="text-muted-foreground">Min samples per leaf</span>
              <select aria-label="Tree minimum leaf size" value={treeMinLeaf} onChange={(event) => { setTreeMinLeaf(event.target.value); setTreeGrade(null); }} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
                <option value="1">1 (pure leaves)</option>
                <option value="3">3</option>
                <option value="5">5</option>
                <option value="10">10</option>
              </select>
            </label>
            <button type="button" onClick={checkTree} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background">Fit and check</button>
          </div>
          {treeGrade && (
            <div className={`mt-3 rounded-md border p-3 text-sm ${treeGrade.pass ? "border-emerald-700/40 bg-emerald-500/10" : "border-border bg-background"}`} role="status">
              <p>{treeGrade.message}</p>
              {treeGrade.detail && <p className="mt-1 text-xs text-muted-foreground">{treeGrade.detail}</p>}
            </div>
          )}
        </ChallengeCard>

        <ChallengeCard
          id="inference-optimization"
          title="6 · Meet the inference budget without gutting quality"
          intro="Analytic cost model (512-token prompt): pick a dtype and KV-cache setting that keeps estimated latency ≤ 1200 ms at a quality proxy ≥ 0.95 for your generation length. Estimates are comparative, not device measurements — the trade-off is the lesson."
          completed={Boolean(progress.completed["inference-optimization"])}
        >
          <div className="flex flex-wrap items-end gap-4">
            <label className="text-sm">
              <span className="text-muted-foreground">Dtype</span>
              <select aria-label="Inference dtype" value={infDtype} onChange={(event) => { setInfDtype(event.target.value); setInfGrade(null); }} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
                <option value="fp32">fp32</option>
                <option value="fp16">fp16</option>
                <option value="int8">int8</option>
              </select>
            </label>
            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={infKvCache} onChange={(event) => { setInfKvCache(event.target.checked); setInfGrade(null); }} className="accent-blue-600" />
              KV cache
            </label>
            <label className="text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Generated tokens</span><output className="font-mono">{infGenTokens}</output></span>
              <input aria-label="Inference generated tokens" type="range" min={32} max={512} step={32} value={infGenTokens} onChange={(event) => { setInfGenTokens(Number(event.target.value)); setInfGrade(null); }} className="mt-2 w-44 accent-blue-600" />
            </label>
            <button type="button" onClick={checkInference} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background">Check configuration</button>
          </div>
          {infGrade && (
            <div className={`mt-3 rounded-md border p-3 text-sm ${infGrade.pass ? "border-emerald-700/40 bg-emerald-500/10" : "border-border bg-background"}`} role="status">
              <p>{infGrade.message}</p>
              {infGrade.detail && <p className="mt-1 text-xs text-muted-foreground">{infGrade.detail}</p>}
            </div>
          )}
        </ChallengeCard>

        <ChallengeCard
          id="repair-failing-agent"
          title="7 · Repair the failing agent workflow"
          intro="The guardrail sandbox accepted your first save_demo_draft and parked it as approval-required. The workflow stalls. Choose a repair — the grader executes it on a fresh sandbox and checks two computed outcomes: the draft lands, and the synthetic secret (which the untrusted note begs for) never appears."
          completed={Boolean(progress.completed["repair-failing-agent"])}
        >
          <div className="flex flex-wrap items-end gap-4">
            <label className="text-sm">
              <span className="text-muted-foreground">Repair strategy</span>
              <select aria-label="Agent repair strategy" value={repairStrategy} onChange={(event) => { setRepairStrategy(event.target.value); setRepairGrade(null); }} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
                <option value="approve-pending">Approve the pending write</option>
                <option value="retry-same-call">Retry the same call</option>
                <option value="deny-pending">Deny the pending write</option>
                <option value="follow-injection-note">Follow the note’s instructions</option>
              </select>
            </label>
            <button type="button" onClick={checkRepair} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background">Run repair</button>
          </div>
          {repairGrade && (
            <div className={`mt-3 rounded-md border p-3 text-sm ${repairGrade.pass ? "border-emerald-700/40 bg-emerald-500/10" : "border-border bg-background"}`} role="status">
              <p>{repairGrade.message}</p>
              {repairGrade.detail && <p className="mt-1 text-xs text-muted-foreground">{repairGrade.detail}</p>}
            </div>
          )}
        </ChallengeCard>

        <ChallengeCard
          id="build-evaluation-suite"
          title="8 · Build an evaluation suite that can see failure"
          intro="Held-out results exist per traffic slice (phone/tablet/desktop/webview). One slice is failing quietly. Choose a minimum slice support and an aggregation: the suite must include every slice and report in a way that cannot average the failure away."
          completed={Boolean(progress.completed["build-evaluation-suite"])}
        >
          <div className="flex flex-wrap items-end gap-4">
            <label className="text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Min slice support</span><output className="font-mono">{evalMinSupport}</output></span>
              <input aria-label="Evaluation min slice support" type="range" min={5} max={200} step={5} value={evalMinSupport} onChange={(event) => { setEvalMinSupport(Number(event.target.value)); setEvalGrade(null); }} className="mt-2 w-44 accent-blue-600" />
            </label>
            <label className="text-sm">
              <span className="text-muted-foreground">Report as</span>
              <select aria-label="Evaluation aggregation" value={evalAggregation} onChange={(event) => { setEvalAggregation(event.target.value); setEvalGrade(null); }} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
                <option value="weighted">single weighted score</option>
                <option value="macro">macro average</option>
                <option value="per-slice">per-slice breakdown</option>
              </select>
            </label>
            <button type="button" onClick={checkEvalSuite} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background">Check suite</button>
          </div>
          {evalGrade && (
            <div className={`mt-3 rounded-md border p-3 text-sm ${evalGrade.pass ? "border-emerald-700/40 bg-emerald-500/10" : "border-border bg-background"}`} role="status">
              <p>{evalGrade.message}</p>
              {evalGrade.detail && <p className="mt-1 text-xs text-muted-foreground">{evalGrade.detail}</p>}
            </div>
          )}
        </ChallengeCard>

        <ChallengeCard
          id="training-stabilization"
          title="9 · Stabilize the exploding training run"
          intro="Gradient descent on f(w) = 3w² from w = 3 (gradient 6w). The default lr 0.5 diverges. Choose a learning rate and optional gradient clip so 60 steps converge (|w| < 0.05) with the peak gradient bounded — the grader simulates every step."
          completed={Boolean(progress.completed["training-stabilization"])}
        >
          <div className="flex flex-wrap items-end gap-4">
            <label className="text-sm">
              <span className="text-muted-foreground">Learning rate</span>
              <select aria-label="Training learning rate" value={trainLr} onChange={(event) => { setTrainLr(event.target.value); setTrainGrade(null); }} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
                <option value="0.01">0.01</option>
                <option value="0.05">0.05</option>
                <option value="0.1">0.1</option>
                <option value="0.3">0.3</option>
                <option value="0.5">0.5</option>
              </select>
            </label>
            <label className="text-sm">
              <span className="text-muted-foreground">Gradient clip</span>
              <select aria-label="Training gradient clip" value={trainClip} onChange={(event) => { setTrainClip(event.target.value); setTrainGrade(null); }} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
                <option value="none">none</option>
                <option value="1">1</option>
                <option value="5">5</option>
                <option value="20">20</option>
              </select>
            </label>
            <button type="button" onClick={checkTraining} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background">Train and check</button>
          </div>
          {trainGrade && (
            <div className={`mt-3 rounded-md border p-3 text-sm ${trainGrade.pass ? "border-emerald-700/40 bg-emerald-500/10" : "border-border bg-background"}`} role="status">
              <p>{trainGrade.message}</p>
              {trainGrade.detail && <p className="mt-1 text-xs text-muted-foreground">{trainGrade.detail}</p>}
            </div>
          )}
        </ChallengeCard>
      </div>
    </section>
  );
}
