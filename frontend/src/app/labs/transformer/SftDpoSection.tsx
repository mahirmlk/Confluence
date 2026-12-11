"use client";

import { useRef, useState } from "react";
import {
  DPO_TRIPLE,
  SFT_HELD_OUT,
  SFT_PAIRS,
  trainDpoOnFixture,
  trainSftOnFixture,
  type TrainingHistoryPoint,
} from "@/lib/transformer/sft-dpo-training";

function LossSparkline({ history, label }: { history: TrainingHistoryPoint[]; label: string }) {
  if (history.length < 2) return null;
  const width = 520;
  const height = 140;
  const margins = { left: 44, right: 12, top: 10, bottom: 22 };
  const values = history.map((p) => p.loss);
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const span = Math.max(1e-9, hi - lo);
  const px = (step: number) => margins.left + (step / Math.max(1, history.at(-1)?.step ?? 1)) * (width - margins.left - margins.right);
  const py = (loss: number) => margins.top + (1 - (loss - lo) / span) * (height - margins.top - margins.bottom);
  const path = history.map((p, i) => `${i === 0 ? "M" : "L"} ${px(p.step).toFixed(1)} ${py(p.loss).toFixed(1)}`).join(" ");
  return (
    <figure aria-label={label}>
      <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-label={`${label}: loss from ${history[0].loss.toFixed(4)} to ${history.at(-1)?.loss.toFixed(4)}`}>
        <rect width={width} height={height} fill="var(--background)" />
        <path d={path} fill="none" stroke="#2563eb" strokeWidth="2" />
        <text x={margins.left} y={height - 6} fontSize="10" className="fill-muted-foreground">step 0 · {history[0].loss.toFixed(3)}</text>
        <text x={width - margins.right} y={height - 6} textAnchor="end" fontSize="10" className="fill-muted-foreground">step {history.at(-1)?.step} · {history.at(-1)?.loss.toFixed(3)}</text>
      </svg>
    </figure>
  );
}

export function SftDpoSection() {
  const [sftHistory, setSftHistory] = useState<TrainingHistoryPoint[]>([]);
  const [sftSummary, setSftSummary] = useState<{ initial: number; final: number; heldBefore: number; heldAfter: number } | null>(null);
  const [dpoHistory, setDpoHistory] = useState<TrainingHistoryPoint[]>([]);
  const [dpoSummary, setDpoSummary] = useState<{ initial: number; final: number; winBefore: number; winAfter: number; chosenBefore: number; chosenAfter: number } | null>(null);
  const [running, setRunning] = useState<"" | "sft" | "dpo">("");
  const [error, setError] = useState("");
  const cancelRef = useRef(false);

  const runSft = async () => {
    if (running) return;
    cancelRef.current = false;
    setRunning("sft");
    setError("");
    setSftSummary(null);
    setSftHistory([]);
    try {
      const result = await trainSftOnFixture({
        steps: 120,
        learningRate: 5,
        momentum: 0.9,
        onProgress: (point) => { if (!cancelRef.current) setSftHistory((current) => [...current.slice(-40), point]); },
      });
      setSftHistory(result.history);
      setSftSummary({
        initial: result.initialLoss,
        final: result.finalLoss,
        heldBefore: result.heldOutLogProbabilityBefore,
        heldAfter: result.heldOutLogProbabilityAfter,
      });
    } catch (runError) {
      setError(runError instanceof Error ? runError.message : "SFT run failed.");
    } finally {
      setRunning("");
    }
  };

  const runDpo = async () => {
    if (running) return;
    cancelRef.current = false;
    setRunning("dpo");
    setError("");
    setDpoSummary(null);
    setDpoHistory([]);
    try {
      const result = await trainDpoOnFixture({
        steps: 120,
        learningRate: 5,
        momentum: 0.9,
        beta: 0.5,
        onProgress: (point) => { if (!cancelRef.current) setDpoHistory((current) => [...current.slice(-40), point]); },
      });
      setDpoHistory(result.history);
      setDpoSummary({
        initial: result.initialLoss,
        final: result.finalLoss,
        winBefore: result.winProbabilityBefore,
        winAfter: result.winProbabilityAfter,
        chosenBefore: result.chosenLogProbabilityBefore,
        chosenAfter: result.chosenLogProbabilityAfter,
      });
    } catch (runError) {
      setError(runError instanceof Error ? runError.message : "DPO run failed.");
    } finally {
      setRunning("");
    }
  };

  return (
    <section className="mt-8 border-t border-border pt-6" aria-labelledby="sft-dpo-title">
      <h2 id="sft-dpo-title" className="text-lg font-semibold">Post-training on the fixture · bounded SFT and DPO runs (W1 only)</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Two real, bounded training runs on this teaching fixture. Only the 16 entries of the MLP input matrix W1 are trainable (the one matrix the fixture accepts externally); gradients are central finite differences of the exact losses below, with momentum. Everything else — embeddings, attention, unembedding — stays frozen at hand-authored values. Movement is modest and held-out change is shown alongside train change: residual/LayerNorm paths dominate this fixture, which is itself the lesson about why subset tuning has limits. No pretrained model is fine-tuned anywhere here.
      </p>

      <div className="mt-3 grid gap-3 text-xs leading-5 text-muted-foreground sm:grid-cols-2">
        <p className="rounded-lg border border-border bg-background p-3">
          <strong className="text-foreground">SFT pairs</strong> (response-token loss = −log p(target)):<br />
          {SFT_PAIRS.map((pair) => <span key={pair.prompt} className="font-mono">“{pair.prompt}” → {pair.target}<br /></span>)}
          Held out (never trained): “{SFT_HELD_OUT.prompt}” → {SFT_HELD_OUT.target}
        </p>
        <p className="rounded-lg border border-border bg-background p-3">
          <strong className="text-foreground">DPO triple</strong> (β = 0.5, reference = frozen fixture):<br />
          prompt “{DPO_TRIPLE.prompt}”, chosen <span className="font-mono">{DPO_TRIPLE.chosen}</span>, rejected <span className="font-mono">{DPO_TRIPLE.rejected}</span><br />
          At initialization policy = reference, so advantages are 0, loss = ln 2 ≈ 0.693, implied win probability = 0.500.
        </p>
      </div>

      <div className="mt-4 flex flex-wrap gap-3">
        <button type="button" onClick={() => void runSft()} disabled={running !== ""} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">
          {running === "sft" ? "Training SFT…" : "Run bounded SFT (120 steps)"}
        </button>
        <button type="button" onClick={() => void runDpo()} disabled={running !== ""} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">
          {running === "dpo" ? "Training DPO…" : "Run bounded DPO (120 steps)"}
        </button>
        <button type="button" onClick={() => { cancelRef.current = true; }} disabled={running === ""} className="rounded-lg border border-border px-3 py-2 text-sm disabled:opacity-40">
          Stop after current chunk
        </button>
      </div>
      {error && <p className="mt-2 rounded border border-destructive/40 px-3 py-2 text-sm text-destructive" role="alert">{error}</p>}

      {sftHistory.length > 1 && (
        <div className="mt-4">
          <h3 className="text-sm font-semibold">SFT loss (train pairs)</h3>
          <LossSparkline history={sftHistory} label="SFT training loss" />
          {sftSummary && (
            <dl className="mt-2 grid gap-2 text-sm sm:grid-cols-3" role="status">
              <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Train loss</dt><dd className="mt-1 font-mono text-base">{sftSummary.initial.toFixed(4)} → {sftSummary.final.toFixed(4)}</dd></div>
              <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Held-out log p (“{SFT_HELD_OUT.prompt}”→{SFT_HELD_OUT.target})</dt><dd className="mt-1 font-mono text-base">{sftSummary.heldBefore.toFixed(3)} → {sftSummary.heldAfter.toFixed(3)}</dd></div>
              <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Trainable parameters</dt><dd className="mt-1 font-mono text-base">16 (W1 only)</dd></div>
            </dl>
          )}
          <p className="mt-2 text-xs text-muted-foreground">Held-out log-probability can dip while train loss falls — the subset overfits its four pairs through a narrow trainable surface. That gap is measured evidence, not a bug to hide.</p>
        </div>
      )}

      {dpoHistory.length > 1 && (
        <div className="mt-4">
          <h3 className="text-sm font-semibold">DPO loss (single preference triple)</h3>
          <LossSparkline history={dpoHistory} label="DPO loss" />
          {dpoSummary && (
            <dl className="mt-2 grid gap-2 text-sm sm:grid-cols-3" role="status">
              <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">DPO loss</dt><dd className="mt-1 font-mono text-base">{dpoSummary.initial.toFixed(4)} → {dpoSummary.final.toFixed(4)}</dd></div>
              <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Implied win probability</dt><dd className="mt-1 font-mono text-base">{dpoSummary.winBefore.toFixed(3)} → {dpoSummary.winAfter.toFixed(3)}</dd></div>
              <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Chosen log p</dt><dd className="mt-1 font-mono text-base">{dpoSummary.chosenBefore.toFixed(3)} → {dpoSummary.chosenAfter.toFixed(3)}</dd></div>
            </dl>
          )}
          <p className="mt-2 text-xs text-muted-foreground">One triple, one trainable matrix: the margin movement is real but tiny, and chosen likelihood can rise here only because the reference is the frozen start — multi-pair DPO on real models has additional failure modes (likelihood displacement) this fixture cannot exhibit.</p>
        </div>
      )}
    </section>
  );
}
