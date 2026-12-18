"use client";

import { useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { resolveCssVarsInSvg } from "@confluence/visualization/colors";
import {
  DPO_TRIPLE,
  SFT_HELD_OUT,
  SFT_PAIRS,
  trainDpoOnFixture,
  trainSftOnFixture,
  type TrainingHistoryPoint,
} from "@confluence/transformer-core/sft-dpo-training";

const SFT_TEX = "\\mathcal{L}_{\\mathrm{SFT}}=-\\log p(\\mathrm{target}\\mid\\mathrm{prompt})";
const DPO_TEX = "\\mathcal{L}_{\\mathrm{DPO}}=-\\log\\sigma\\left(\\beta\\left[\\log\\frac{\\pi(\\mathrm{chosen})}{\\pi_{\\mathrm{ref}}(\\mathrm{chosen})}-\\log\\frac{\\pi(\\mathrm{rejected})}{\\pi_{\\mathrm{ref}}(\\mathrm{rejected})}\\right]\\right)";

function LossSparkline({ history, label }: { history: TrainingHistoryPoint[]; label: string }) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", "520");
    clone.setAttribute("height", "140");
    const text = resolveCssVarsInSvg(new XMLSerializer().serializeToString(clone));
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${label.toLowerCase().replaceAll(" ", "-")}.svg`;
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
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
      <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-label={`${label}: loss from ${history[0].loss.toFixed(4)} to ${history.at(-1)?.loss.toFixed(4)}`}>
        <rect width={width} height={height} fill="var(--background)" />
        <path d={path} fill="none" stroke="var(--data-blue)" strokeWidth="2" />
        <text x={margins.left} y={height - 6} fontSize="10" className="fill-muted-foreground">step 0 · {history[0].loss.toFixed(3)}</text>
        <text x={width - margins.right} y={height - 6} textAnchor="end" fontSize="10" className="fill-muted-foreground">step {history.at(-1)?.step} · {history.at(-1)?.loss.toFixed(3)}</text>
      </svg>
      <button type="button" onClick={exportFigureSvg} className="mt-1 rounded border border-border px-2 py-1 text-xs hover:bg-secondary">Export figure SVG</button>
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
  const [prediction, setPrediction] = useState<"rises" | "falls" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const equationHtml = useMemo(() => ({
    sft: katex.renderToString(SFT_TEX, { throwOnError: false }),
    dpo: katex.renderToString(DPO_TEX, { throwOnError: false }),
  }), []);
  const actualHeldDirection: "rises" | "falls" | null = !sftSummary ? null : sftSummary.heldAfter > sftSummary.heldBefore ? "rises" : "falls";
  const exportPython = () => {
    const lines = [
      "# Verify the DPO initialization identities and report measured run deltas.",
      "import math",
      "print(f\"DPO init loss = -log(sigma(0)) = {math.log(2):.4f} (both advantages are 0 at init)\")",
      "print(f\"DPO init win probability = {0.5:.3f}\")",
    ];
    if (sftSummary) lines.push(`print(f"SFT train loss {sftSummary.initial.toFixed(4)} -> {sftSummary.final.toFixed(4)}; held-out log p {sftSummary.heldBefore.toFixed(3)} -> {sftSummary.heldAfter.toFixed(3)} (delta {((sftSummary.heldAfter - sftSummary.heldBefore) >= 0 ? "+" : "")}${(sftSummary.heldAfter - sftSummary.heldBefore).toFixed(3)})")`);
    if (dpoSummary) lines.push(`print(f"DPO loss {dpoSummary.initial.toFixed(4)} -> {dpoSummary.final.toFixed(4)}; win prob {dpoSummary.winBefore.toFixed(3)} -> {dpoSummary.winAfter.toFixed(3)}")`);
    lines.push("");
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "sft-dpo-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const runSft = async () => {
    if (running) return;
    cancelRef.current = false;
    setRunning("sft");
    setError("");
    setSftSummary(null);
    setSftHistory([]);
    setPredictionChecked(false);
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
          <strong className="text-foreground">SFT pairs</strong> (response-token loss <span role="math" aria-label="SFT loss" dangerouslySetInnerHTML={{ __html: equationHtml.sft }} />):<br />
          {SFT_PAIRS.map((pair) => <span key={pair.prompt} className="font-mono">“{pair.prompt}” → {pair.target}<br /></span>)}
          Held out (never trained): “{SFT_HELD_OUT.prompt}” → {SFT_HELD_OUT.target}
        </p>
        <p className="rounded-lg border border-border bg-background p-3">
          <strong className="text-foreground">DPO triple</strong> (β = 0.5, reference = frozen fixture):<br />
          prompt “{DPO_TRIPLE.prompt}”, chosen <span className="font-mono">{DPO_TRIPLE.chosen}</span>, rejected <span className="font-mono">{DPO_TRIPLE.rejected}</span><br />
          <span role="math" aria-label="DPO loss" dangerouslySetInnerHTML={{ __html: equationHtml.dpo }} /><br />
          At initialization policy = reference, so advantages are 0, loss = ln 2 ≈ 0.693, implied win probability = 0.500.
        </p>
      </div>

      <section className="mt-4 rounded-lg border border-border bg-card p-4" aria-labelledby="sft-predict-title">
        <h3 id="sft-predict-title" className="text-sm font-semibold">Predict before you train SFT</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          SFT fits only the four training pairs, through only the 16 W1 entries. Predict what happens to the held-out pair’s log-probability after 120 steps: does it rise (generalization through the shared matrix) or fall (narrow-surface overfitting)? The check grades against the measured held-out change below. Starting a new SFT run resets the check.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Held-out direction prediction">
          <button type="button" aria-pressed={prediction === "rises"} onClick={() => { setPrediction("rises"); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === "rises" ? "bg-secondary" : ""}`}>held-out log p rises</button>
          <button type="button" aria-pressed={prediction === "falls"} onClick={() => { setPrediction("falls"); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === "falls" ? "bg-secondary" : ""}`}>held-out log p falls</button>
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !sftSummary} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && sftSummary && actualHeldDirection && (
          <p role="status" className="mt-2 text-sm">{prediction === actualHeldDirection
            ? `Correct: held-out log p ${actualHeldDirection} (${sftSummary.heldBefore.toFixed(3)} → ${sftSummary.heldAfter.toFixed(3)}) while train loss fell to ${sftSummary.final.toFixed(4)}.`
            : `Not this time: held-out log p ${actualHeldDirection} (${sftSummary.heldBefore.toFixed(3)} → ${sftSummary.heldAfter.toFixed(3)}) even as train loss fell to ${sftSummary.final.toFixed(4)} — the train/held-out gap is the lesson.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. SFT on pairs</strong> — minimize −log p(target) over the 4 training prompts, W1 only.</li>
          <li><strong className="text-foreground">2. DPO on the triple</strong> — raise chosen over rejected relative to the frozen reference (β=0.5).</li>
          <li><strong className="text-foreground">3. Compare movements</strong> — train vs held-out, chosen vs win probability: subset tuning has limits.</li>
        </ol>
        <details className="mt-3 rounded-lg border border-border p-3">
          <summary className="cursor-pointer text-xs font-semibold">Derivation (expandable): why DPO starts at ln 2, and why finite differences bound the movement</summary>
          <p className="mt-2 text-xs leading-5 text-muted-foreground">
            At initialization the policy is the reference, so every log-ratio log[π/π_ref] is exactly 0, the bracketed advantage margin is 0, and the DPO loss is −log σ(0) = −log(1/2) = ln 2 ≈ 0.693 with implied win probability exp(−loss) = 0.500 — the panel values above are identities, not measurements. Training lowers it only by separating chosen from rejected log-ratios, scaled by β: smaller β softens the implied preference temperature. Gradients here are central finite differences, [L(W+εe)−L(W−εe)]/(2ε) with ε=1e-5 over the 16 W1 entries (error O(ε²) for smooth losses, at 32 forward evaluations per step) — exact enough to train, and a reminder that gradient estimation strategy is part of the experiment design. Only W1 moves: embeddings, attention, LayerNorms, and unembedding stay frozen, and the residual stream they dominate limits how far 120 steps can shift output distributions. That modest movement is itself the measured lesson about subset tuning.
          </p>
        </details>
      </section>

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
        <button type="button" onClick={exportPython} disabled={!sftSummary && !dpoSummary} className="rounded-lg border border-border px-3 py-2 text-sm font-medium hover:bg-secondary disabled:cursor-not-allowed disabled:opacity-40">
          Export Python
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
              <div className={`rounded-lg border bg-background p-3 ${predictionChecked && actualHeldDirection ? (prediction === actualHeldDirection ? "border-emerald-600" : "border-amber-500") : "border-border"}`}><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Held-out log p (“{SFT_HELD_OUT.prompt}”→{SFT_HELD_OUT.target})</dt><dd className="mt-1 font-mono text-base">{sftSummary.heldBefore.toFixed(3)} → {sftSummary.heldAfter.toFixed(3)}</dd></div>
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

      <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the SFT/DPO subsection: KaTeX SFT/DPO loss formulas, held-out-direction prediction, step strip, expandable DPO-init/finite-difference derivation, sparkline exports + Python identity/delta check) · live computation uses only the current browser page. Next in the lab sequence: sampling from the post-trained distribution (<a className="underline underline-offset-2" href="/labs/text-generation">/labs/text-generation</a>).</p>
    </section>
  );
}
