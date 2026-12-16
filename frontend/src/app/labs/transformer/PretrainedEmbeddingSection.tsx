"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { PRETRAINED_EMBEDDING_MODEL } from "@confluence/transformer-core/pretrained-embeddings";

const COS_TEX = "\\cos(u,v)=\\frac{u\\cdot v}{\\|u\\|\\,\\|v\\|}";
const UNIT_NORM_TEX = "\\|u\\|=\\|v\\|=1\\ \\Rightarrow\\ \\cos(u,v)=u\\cdot v";

type WorkerResult = {
  engine: string;
  vectors: number[][];
  scores: number[];
  nearestCandidateIndex: number;
};

type ProgressState = { label: string; percent: number | null };

const CANDIDATE_LABELS = ["Candidate A", "Candidate B"] as const;

export function PretrainedEmbeddingSection() {
  const [query, setQuery] = useState("the cat sits on the mat");
  const [candidateA, setCandidateA] = useState("a feline rests on the rug");
  const [candidateB, setCandidateB] = useState("stocks fell sharply today");
  const [prediction, setPrediction] = useState("");
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [activeCandidate, setActiveCandidate] = useState<number | null>(null);
  const [status, setStatus] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [progress, setProgress] = useState<ProgressState | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [result, setResult] = useState<WorkerResult | null>(null);
  const workerRef = useRef<Worker | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  useEffect(() => { setPredictionChecked(false); setResult(null); setStatus("idle"); setErrorMessage(null); }, [query, candidateA, candidateB]);
  useEffect(() => () => { workerRef.current?.terminate(); workerRef.current = null; }, []);

  const equationHtml = useMemo(() => ({
    cos: katex.renderToString(COS_TEX, { throwOnError: false }),
    unitNorm: katex.renderToString(UNIT_NORM_TEX, { throwOnError: false }),
  }), []);

  const actualNearestLabel = result
    ? CANDIDATE_LABELS[result.nearestCandidateIndex] ?? null
    : null;

  const run = () => {
    workerRef.current?.terminate();
    const worker = new Worker(new URL("./pretrained.worker.ts", import.meta.url), { type: "module" });
    workerRef.current = worker;
    setStatus("loading");
    setErrorMessage(null);
    setProgress({ label: "Starting worker", percent: null });
    worker.onmessage = (event: MessageEvent<unknown>) => {
      const data = event.data as {
        type?: unknown; engine?: unknown; vectors?: unknown; scores?: unknown;
        nearestCandidateIndex?: unknown; message?: unknown;
        file?: unknown; status?: unknown; loaded?: unknown; total?: unknown; progress?: unknown;
      } | null;
      if (!data || typeof data !== "object") return;
      if (data.type === "progress") {
        const loaded = typeof data.loaded === "number" && typeof data.total === "number" && data.total > 0
          ? (data.loaded / data.total) * 100
          : typeof data.progress === "number" ? data.progress : null;
        setProgress({
          label: typeof data.file === "string" ? data.file : typeof data.status === "string" ? data.status : "Loading model",
          percent: loaded,
        });
        return;
      }
      if (data.type === "error") {
        setStatus("error");
        setErrorMessage(typeof data.message === "string" ? data.message : "Pretrained embedding run failed.");
        worker.terminate();
        workerRef.current = null;
        return;
      }
      if (data.type === "result" && Array.isArray(data.vectors) && Array.isArray(data.scores)
        && typeof data.engine === "string" && typeof data.nearestCandidateIndex === "number") {
        setResult({
          engine: data.engine,
          vectors: data.vectors as number[][],
          scores: data.scores as number[],
          nearestCandidateIndex: data.nearestCandidateIndex,
        });
        setStatus("ready");
        worker.terminate();
        workerRef.current = null;
      }
    };
    worker.onerror = () => {
      setStatus("error");
      setErrorMessage("The pretrained-embedding worker failed to start. Reload the page and try again.");
      workerRef.current = null;
    };
    worker.postMessage({ texts: [query, candidateA, candidateB] });
  };

  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", "560");
    clone.setAttribute("height", "220");
    const text = new XMLSerializer().serializeToString(clone);
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "pretrained-embedding-cosines.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const exportPython = () => {
    if (!result) return;
    const texts = [query, candidateA, candidateB];
    const lines = [
      "# Recompute the exact cosines from the vectors returned by the pinned",
      "# pretrained model in this browser run (plain Python, no model re-run).",
      "import math",
      `texts = ${JSON.stringify(texts)}`,
      `vectors = [${result.vectors.map((row) => `[${row.map((v) => v.toFixed(6)).join(", ")}]`).join(", ")}]`,
      "def cosine(u, v):",
      "    dot = sum(x * y for x, y in zip(u, v))",
      "    return dot / (math.sqrt(sum(x * x for x in u)) * math.sqrt(sum(y * y for y in v)))",
      "for i, text in enumerate(texts[1:], start=1):",
      "    print(i, text, round(cosine(vectors[0], vectors[i]), 6))",
      `print("nearest candidate index:", ${result.nearestCandidateIndex})`,
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "pretrained-embedding-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const candidates = [
    { label: CANDIDATE_LABELS[0], text: candidateA },
    { label: CANDIDATE_LABELS[1], text: candidateB },
  ];
  const scoreMax = result ? Math.max(...result.scores.map((s) => Math.abs(s)), 1e-12) : 1;

  return (
    <section className="mt-8 border-t border-border pt-6" aria-labelledby="pretrained-embedding-title">
      <h2 id="pretrained-embedding-title" className="text-lg font-semibold">Pretrained embeddings · a real pinned sentence model in a worker</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Model card: <span className="font-mono">{PRETRAINED_EMBEDDING_MODEL.id}</span> at revision{" "}
        <span className="font-mono">{PRETRAINED_EMBEDDING_MODEL.revision.slice(0, 12)}…</span> ({PRETRAINED_EMBEDDING_MODEL.license} license),{" "}
        {PRETRAINED_EMBEDDING_MODEL.dtype}-quantized ONNX via Transformers.js, {PRETRAINED_EMBEDDING_MODEL.dimensions}-dimensional mean-pooled, L2-normalized vectors.
        Unlike the authored teaching vectors above, these come from a <strong className="text-foreground">pretrained model</strong> fetched from the Hugging Face Hub on first run
        (about 23&nbsp;MB, then served from this browser&apos;s Cache Storage) and executed locally in a dedicated worker — WebGPU when available, CPU/WASM otherwise.
        Nothing is sent to a server for inference; with no network and no cache the run fails openly below instead of inventing scores.
      </p>

      <section className="mt-4 rounded-lg border border-border bg-card p-4" aria-labelledby="pretrained-predict-title">
        <h3 id="pretrained-predict-title" className="text-sm font-semibold">Predict before you embed</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          Predict which candidate the pinned model will place closest (by cosine) to the query, then run it and check against the measured scores.
          Editing any text resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Closest candidate prediction">
          <label className="text-sm text-muted-foreground" htmlFor="pretrained-prediction">Closest candidate will be
            <select id="pretrained-prediction" value={prediction} onChange={(event) => { setPrediction(event.target.value); setPredictionChecked(false); }} className="ml-2 rounded-md border border-border bg-background px-2 py-1.5 text-foreground">
              <option value="">Choose a candidate</option>
              {CANDIDATE_LABELS.map((label) => <option key={label} value={label}>{label}</option>)}
            </select>
          </label>
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !actualNearestLabel} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && actualNearestLabel && (
          <p role="status" className="mt-2 text-sm">{prediction === actualNearestLabel
            ? `Correct: the measured nearest candidate is ${actualNearestLabel} (cosine ${result?.scores[result.nearestCandidateIndex]?.toFixed(3)}).`
            : `Not this time: the measured nearest candidate is ${actualNearestLabel}. Compare both measured cosines below before asking the model again.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Load the pinned model</strong> — real download/init progress from the worker; cached afterwards.</li>
          <li><strong className="text-foreground">2. Embed query + candidates</strong> — one batched mean-pooled, normalized forward pass locally.</li>
          <li><strong className="text-foreground">3. Compare exact cosines</strong> — measured from the returned vectors, never estimated.</li>
        </ol>
      </section>

      <div className="mt-4 grid gap-3 sm:grid-cols-3">
        <label className="text-sm">
          <span className="text-muted-foreground">Query sentence</span>
          <input aria-label="Pretrained embedding query" type="text" value={query} onChange={(event) => setQuery(event.target.value)} className="mt-1 block w-full rounded-md border border-border bg-background px-2 py-1.5" />
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Candidate A</span>
          <input aria-label="Pretrained embedding candidate A" type="text" value={candidateA} onChange={(event) => setCandidateA(event.target.value)} className="mt-1 block w-full rounded-md border border-border bg-background px-2 py-1.5" />
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Candidate B</span>
          <input aria-label="Pretrained embedding candidate B" type="text" value={candidateB} onChange={(event) => setCandidateB(event.target.value)} className="mt-1 block w-full rounded-md border border-border bg-background px-2 py-1.5" />
        </label>
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-3">
        <button type="button" onClick={run} disabled={status === "loading"} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">
          {status === "loading" ? "Embedding…" : "Embed with pretrained model"}
        </button>
        <span role="status" className="text-xs text-muted-foreground">
          {status === "loading" && progress ? `${progress.label}${progress.percent !== null ? ` · ${progress.percent.toFixed(0)}%` : ""}` : ""}
          {status === "ready" && result ? `Measured locally on ${result.engine} · ${PRETRAINED_EMBEDDING_MODEL.id}` : ""}
        </span>
      </div>
      {status === "loading" && progress?.percent !== null && progress?.percent !== undefined && (
        <div className="mt-2 h-2 w-full max-w-md rounded bg-secondary" role="progressbar" aria-valuenow={Math.round(progress.percent)} aria-valuemin={0} aria-valuemax={100} aria-label="Model download progress">
          <div className="block h-2 rounded bg-blue-600" style={{ width: `${Math.min(100, Math.max(0, progress.percent))}%` }} />
        </div>
      )}
      {status === "error" && errorMessage && (
        <p role="alert" className="mt-3 rounded-md border border-border bg-card p-3 text-sm">
          Pretrained embedding unavailable: {errorMessage} First runs need network access to the Hugging Face Hub (the ~23&nbsp;MB quantized model is then cached in this browser); offline loads fail here rather than showing fabricated similarities.
        </p>
      )}

      {result && (
        <figure className="mt-5" aria-labelledby="pretrained-cosines-caption">
          <svg ref={svgRef} viewBox="0 0 560 220" className="h-auto w-full rounded-lg border border-border bg-card" role="img" aria-labelledby="pretrained-cosines-title pretrained-cosines-desc">
            <title id="pretrained-cosines-title">Measured cosine similarities from the pinned pretrained model</title>
            <desc id="pretrained-cosines-desc">
              Cosine of the query against candidate A ({result.scores[0]?.toFixed(3)}) and candidate B ({result.scores[1]?.toFixed(3)}), computed in this browser by {PRETRAINED_EMBEDDING_MODEL.id} on {result.engine}.
            </desc>
            {candidates.map((candidate, index) => {
              const score = result.scores[index] ?? 0;
              const group = index === result.nearestCandidateIndex ? "nearest" : "other";
              return (
                <g key={candidate.label} opacity={activeCandidate === null || activeCandidate === index ? 1 : 0.15}>
                  <text x={8} y={52 + index * 84} fontSize="12" className="fill-foreground">{candidate.label}</text>
                  <text x={8} y={68 + index * 84} fontSize="11" className="fill-foreground">{candidate.text.slice(0, 42)}</text>
                  <rect x={8} y={76 + index * 84} width={544} height={14} rx={3} className="fill-secondary" />
                  <rect x={8} y={76 + index * 84} width={Math.max(2, (Math.abs(score) / scoreMax) * 544)} height={14} rx={3} fill={group === "nearest" ? "#2563eb" : "#d97706"} />
                  <text x={8} y={104 + index * 84} fontSize="12" className="fill-foreground">cos = {score.toFixed(3)}{group === "nearest" ? " · nearest" : ""}</text>
                </g>
              );
            })}
          </svg>
          <figcaption id="pretrained-cosines-caption" className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
            <button type="button" aria-pressed={activeCandidate === 0} onClick={() => setActiveCandidate((current) => (current === 0 ? null : 0))} className={`inline-flex items-center rounded px-1 ${activeCandidate === 0 ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-2.5 w-2.5 rounded-full bg-amber-600" />Candidate A</button>
            <button type="button" aria-pressed={activeCandidate === 1} onClick={() => setActiveCandidate((current) => (current === 1 ? null : 1))} className={`inline-flex items-center rounded px-1 ${activeCandidate === 1 ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-2.5 w-2.5 rounded-full bg-amber-600" />Candidate B</button>
            <span>engine: {result.engine} · vectors: {result.vectors.length} × {result.vectors[0]?.length ?? 0} (returned by the model, rounded to 6 dp for display)</span>
            <button type="button" onClick={exportFigureSvg} disabled={!result} className="rounded border border-border px-2 py-1 hover:bg-secondary disabled:opacity-50">Export figure SVG</button>
            <button type="button" onClick={exportPython} disabled={!result} className="rounded border border-border px-2 py-1 hover:bg-secondary disabled:opacity-50">Export Python</button>
          </figcaption>
        </figure>
      )}

      <div className="mt-4 rounded-lg border border-border bg-background p-3 text-xs leading-5 text-muted-foreground">
        <p><span role="math" aria-label="cosine similarity" dangerouslySetInnerHTML={{ __html: equationHtml.cos }} /> · <span role="math" aria-label="unit-normalized cosine" dangerouslySetInnerHTML={{ __html: equationHtml.unitNorm }} /></p>
        <details className="mt-3 rounded-md border border-border p-3">
          <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): mean pooling, normalization, and what quantization changes</summary>
          <p className="mt-2">
            The pipeline mean-pools the last hidden states over non-padding tokens and L2-normalizes each sentence vector to unit length. For unit vectors the cosine denominator is 1, so cosine similarity reduces to the plain dot product above — the ranking is exact arithmetic on the returned vectors. Two honest caveats: the {PRETRAINED_EMBEDDING_MODEL.dtype} quantization stores int8-rounded weights, so the vectors (and therefore the third decimal of a score) are approximate relative to the fp32 model; and cosine on sentence embeddings measures learned topical/statistical closeness in this model&apos;s training sense, not a human judgment of synonymy. Scores here are always recomputed from the returned vectors, so the arithmetic you see is exact even where the model is approximate.
          </p>
        </details>
      </div>

      <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the pretrained-embedding subsection: KaTeX cosine + unit-norm identity, closest-candidate prediction, step strip, expandable pooling/quantization derivation, candidate highlighting, SVG + Python exports; LLM-01 pretrained path with pinned revision/license and labeled WebGPU/CPU fallback) · inference runs locally in a dedicated worker; only the one-time model download uses the network. Next in this lab: <a className="underline underline-offset-2" href="#sft-dpo-title">SFT/DPO post-training below</a> (follow-up audit).</p>
    </section>
  );
}
