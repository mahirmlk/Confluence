"use client";

import { useEffect, useRef, useState } from "react";
import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { JavaScriptRunCoordinator } from "@confluence/compute-core/javascript-run-coordinator";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";
import {
  formatByteEstimate,
  formatInteger,
  INFERENCE_EFFICIENCY_CONTENT_VERSION,
  serializeEfficiencyEstimate,
  type EfficiencyConfig,
  type EfficiencyEstimate,
} from "@confluence/llm-core/inference-efficiency";

const INITIAL: EfficiencyConfig = {
  hiddenSize: 768,
  layers: 24,
  queryHeads: 12,
  kvHeads: 3,
  batchSize: 1,
  promptTokens: 128,
  generatedTokens: 64,
  vocabularySize: 32_000,
  ffnMultiplier: 4,
  tileSize: 64,
};

const queryHeadsForWidth = (width: number) => [8, 12, 16, 24, 32].filter((heads) => width % heads === 0);

function SelectField({ label, value, values, onChange }: {
  label: string;
  value: number;
  values: number[];
  onChange: (value: number) => void;
}) {
  return (
    <label className="block text-sm">
      <span className="mb-1 block text-muted-foreground">{label}</span>
      <select
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className="w-full rounded border border-border bg-background px-3 py-2 text-foreground focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring"
      >
        {values.map((option) => <option key={option} value={option}>{option.toLocaleString()}</option>)}
      </select>
    </label>
  );
}

function Metric({ label, value, detail }: { label: string; value: string; detail: string }) {
  return (
    <div className="rounded border border-border bg-card p-4">
      <div className="text-xs uppercase tracking-wide text-muted-foreground">{label}</div>
      <div className="mt-2 break-words text-xl font-semibold tabular-nums text-foreground">{value}</div>
      <div className="mt-1 text-xs leading-5 text-muted-foreground">{detail}</div>
    </div>
  );
}

function FlopBar({ label, value, maximum, color }: { label: string; value: bigint; maximum: bigint; color: string }) {
  const width = maximum === BigInt(0) ? 0 : Math.max(1, Number(value * BigInt(10_000) / maximum) / 100);
  return (
    <div className="space-y-2">
      <div className="flex items-baseline justify-between gap-4 text-sm">
        <span className="font-medium text-foreground">{label}</span>
        <span className="font-mono text-muted-foreground">{formatInteger(value)} FLOPs</span>
      </div>
      <div className="h-3 overflow-hidden rounded bg-secondary" role="img" aria-label={`${label}: ${formatInteger(value)} estimated floating-point operations`}>
        <div className="h-full" style={{ width: `${width}%`, backgroundColor: color }} />
      </div>
    </div>
  );
}

export function InferenceEfficiencyLab() {
  const [config, setConfig] = useState(INITIAL);
  const [mode, setMode] = useState<"MHA" | "GQA" | "MQA">("GQA");
  const [estimateState, setEstimateState] = useState<{
    configKey: string;
    estimate: EfficiencyEstimate;
    runId: string;
    completedAt: string;
    provenance: Record<string, unknown>;
  } | null>(null);
  const [computeStatus, setComputeStatus] = useState("Starting the local estimate worker…");
  const [computeError, setComputeError] = useState<string | null>(null);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  const configKey = JSON.stringify(config);
  const queryHeadChoices = queryHeadsForWidth(config.hiddenSize);
  const estimate = estimateState?.configKey === configKey ? estimateState.estimate : null;

  useEffect(() => {
    let current = true;
    let runId: string | null = null;
    setEstimateState(null);
    setComputeError(null);
    setComputeStatus("Computing exact analytic estimates in a local worker…");
    const coordinator = coordinatorRef.current ?? (coordinatorRef.current = new JavaScriptRunCoordinator({
      "inference-efficiency": () => new Worker(new URL("./inference.worker.ts", import.meta.url), { type: "module", name: "confluence-inference-efficiency" }),
    }));
    const run = coordinator.start<EfficiencyEstimate>("inference-efficiency", { config }, () => {});
    runId = run.runId;
    void run.promise.then(({ result, provenance, completedAt }) => {
      if (!current) return;
      if (JSON.stringify(result.config) !== configKey) {
        setComputeError("The inference worker returned an estimate for a different configuration.");
        setComputeStatus("The local estimate is unavailable for this configuration.");
        return;
      }
      setEstimateState({ configKey, estimate: result, runId: run.runId, completedAt, provenance });
      setComputeStatus(`Analytic estimate calculated in a local worker · ${provenance.worker_elapsed_ms ?? "unreported"} ms worker time.`);
    }).catch((cause: unknown) => {
      if (!current || (cause instanceof DOMException && cause.name === "AbortError")) return;
      setComputeError(cause instanceof Error ? cause.message : "The local efficiency estimate could not be completed.");
      setComputeStatus("The local estimate is unavailable for this browser or configuration.");
    });
    return () => {
      current = false;
      if (runId !== null) void coordinator.cancel(runId);
    };
  }, [config, configKey]);

  const update = (patch: Partial<EfficiencyConfig>) => {
    setConfig((current) => {
      const next = { ...current, ...patch };
      if (patch.hiddenSize !== undefined) {
        if (next.hiddenSize % next.queryHeads !== 0) next.queryHeads = queryHeadsForWidth(next.hiddenSize)[0] ?? 8;
        next.kvHeads = mode === "MHA" ? next.queryHeads : mode === "MQA" ? 1 : Math.max(1, next.queryHeads / 4);
      }
      if (patch.queryHeads !== undefined) {
        next.kvHeads = mode === "MHA" ? next.queryHeads : mode === "MQA" ? 1 : Math.max(1, next.queryHeads / 4);
      }
      return next;
    });
  };

  const selectMode = (nextMode: "MHA" | "GQA" | "MQA") => {
    setMode(nextMode);
    setConfig((current) => ({
      ...current,
      kvHeads: nextMode === "MHA" ? current.queryHeads : nextMode === "MQA" ? 1 : Math.max(1, current.queryHeads / 4),
    }));
  };

  if (!estimate) {
    return (
      <main className="min-h-screen bg-background text-foreground">
        <Navbar />
        <div className="mx-auto max-w-7xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
          <header className="max-w-3xl">
            <div className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">LLM-04 · Local resource calculator</div>
            <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Inference efficiency</h1>
            <p className="mt-4 text-base leading-7 text-muted-foreground">Inspect how sequence length, grouped key/value heads, cache policy, and numeric precision change analytic memory and operation estimates.</p>
          </header>
          <p className="mt-8 rounded border border-border bg-secondary/50 p-4 text-sm" role={computeError ? "alert" : "status"} aria-live="polite">
            {computeError ? `${computeStatus} ${computeError}` : computeStatus}
          </p>
        </div>
        <Footer />
      </main>
    );
  }

  const maximumFlops = estimate.cacheOnTotalFlops > estimate.uncachedTotalFlops
    ? estimate.cacheOnTotalFlops
    : estimate.uncachedTotalFlops;
  const totalMemoryAtFp16 = estimate.precisions.find((precision) => precision.precision === "fp16")!;
  const memoryTotal = totalMemoryAtFp16.weightBytes + totalMemoryAtFp16.kvCacheBytes;

  return (
    <main className="min-h-screen bg-background text-foreground">
      <Navbar />
      <div className="mx-auto max-w-7xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
        <header className="max-w-3xl">
          <div className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">LLM-04 · Local resource calculator</div>
          <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Inference efficiency</h1>
          <p className="mt-4 text-base leading-7 text-muted-foreground">
            Inspect how sequence length, grouped key/value heads, cache policy, and numeric precision change analytic memory and operation estimates.
          </p>
          <p className="mt-3 text-xs text-muted-foreground" role="status" aria-live="polite">{computeStatus}</p>
        </header>

        <section aria-labelledby="provenance-heading" className="mt-8 rounded border border-border bg-secondary/50 p-4 sm:p-5">
          <h2 id="provenance-heading" className="font-semibold">What these numbers mean</h2>
          <p className="mt-2 text-sm leading-6 text-muted-foreground">
            This page runs formulas for a simplified decoder-only architecture. It does not load or execute a language model. Memory values are raw tensor/parameter payload estimates; latency, tokens per second, peak device memory, and output quality are not measured here.
          </p>
        </section>

        <div className="mt-8 grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
          <section aria-labelledby="controls-heading" className="rounded border border-border bg-card p-5 sm:p-6">
            <div className="flex items-end justify-between gap-4">
              <div>
                <h2 id="controls-heading" className="text-xl font-semibold">Architecture and workload</h2>
                <p className="mt-1 text-sm text-muted-foreground">Every change recalculates local estimates.</p>
              </div>
              <button
                type="button"
                onClick={() => { setConfig(INITIAL); setMode("GQA"); }}
                className="rounded border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring"
              >
                Reset
              </button>
            </div>

            <fieldset className="mt-6">
              <legend className="text-sm font-medium">Key/value head layout</legend>
              <div className="mt-2 grid grid-cols-3 gap-2">
                {(["MHA", "GQA", "MQA"] as const).map((item) => (
                  <button
                    key={item}
                    type="button"
                    aria-pressed={mode === item}
                    onClick={() => selectMode(item)}
                    className={`rounded border px-3 py-2 text-sm focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring ${mode === item ? "border-foreground bg-foreground text-background" : "border-border hover:bg-secondary"}`}
                  >
                    {item}
                  </button>
                ))}
              </div>
              <p className="mt-2 text-xs leading-5 text-muted-foreground">
                {mode === "MHA" ? "One K/V head per query head." : mode === "GQA" ? `${config.queryHeads / config.kvHeads} query heads share each K/V head.` : "All query heads share one K/V head."}
              </p>
            </fieldset>

            <div className="mt-5 grid grid-cols-2 gap-4 sm:grid-cols-3">
              <SelectField label="Hidden width d" value={config.hiddenSize} values={[512, 768, 1024, 1536, 2048, 4096]} onChange={(hiddenSize) => update({ hiddenSize })} />
              <SelectField label="Query heads H" value={config.queryHeads} values={queryHeadChoices} onChange={(queryHeads) => update({ queryHeads })} />
              <SelectField label="Layers L" value={config.layers} values={[1, 12, 24, 32, 48, 80, 96]} onChange={(layers) => update({ layers })} />
              <SelectField label="Batch B" value={config.batchSize} values={[1, 2, 4, 8, 16]} onChange={(batchSize) => update({ batchSize })} />
              <SelectField label="FFN width / d" value={config.ffnMultiplier} values={[2, 3, 4, 6, 8]} onChange={(ffnMultiplier) => update({ ffnMultiplier })} />
              <SelectField label="Vocabulary V" value={config.vocabularySize} values={[16_000, 32_000, 50_000, 100_000, 200_000]} onChange={(vocabularySize) => update({ vocabularySize })} />
            </div>

            <div className="mt-7 border-t border-border pt-5">
              <h3 className="font-medium">Prompt and output budget</h3>
              <p className="mt-1 text-xs text-muted-foreground">Reserved context is capped at 8,192 tokens. These are counts, not tokenizer output.</p>
              <div className="mt-4 grid grid-cols-2 gap-4">
                <label className="block text-sm">
                  <span className="mb-1 block text-muted-foreground">Prompt tokens</span>
                  <input type="number" min={1} max={8192 - config.generatedTokens} step={1} value={config.promptTokens} onChange={(event) => update({ promptTokens: Math.max(1, Math.min(8192 - config.generatedTokens, Number(event.target.value) || 1)) })} className="w-full rounded border border-border bg-background px-3 py-2 tabular-nums focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring" />
                </label>
                <label className="block text-sm">
                  <span className="mb-1 block text-muted-foreground">Generated tokens</span>
                  <input type="number" min={1} max={512} step={1} value={config.generatedTokens} onChange={(event) => update({ generatedTokens: Math.max(1, Math.min(512, Number(event.target.value) || 1)) })} className="w-full rounded border border-border bg-background px-3 py-2 tabular-nums focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring" />
                </label>
                <label className="col-span-2 block text-sm">
                  <span className="mb-1 block text-muted-foreground">FlashAttention concept tile width</span>
                  <select value={config.tileSize} onChange={(event) => update({ tileSize: Number(event.target.value) })} className="w-full rounded border border-border bg-background px-3 py-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">
                    {[16, 32, 64, 128, 256].map((size) => <option key={size}>{size}</option>)}
                  </select>
                </label>
              </div>
            </div>
          </section>

          <section aria-labelledby="results-heading" className="space-y-6">
            <div>
              <h2 id="results-heading" className="text-xl font-semibold">Estimated footprint</h2>
              <p className="mt-1 text-sm text-muted-foreground">Analytic estimates under the assumptions below; no hardware is probed.</p>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <Metric label="K/V cache shape" value={estimate.cacheShape.join(" × ")} detail="[K-or-V, layers, batch, K/V heads, reserved tokens, head dimension]" />
              <Metric label="K/V cache elements" value={formatInteger(estimate.cacheElements)} detail={`K and V values across ${config.layers} layers · ${mode} · reservation ${config.promptTokens + config.generatedTokens} tokens`} />
              <Metric label="Tied model parameters" value={formatInteger(estimate.parameterCount)} detail="Simplified weight count · includes one shared token embedding/output table" />
              <Metric label="FP16 weights + K/V" value={formatByteEstimate(memoryTotal)} detail={`${formatByteEstimate(totalMemoryAtFp16.weightBytes)} weights + ${formatByteEstimate(totalMemoryAtFp16.kvCacheBytes)} cache · raw payload only`} />
            </div>

            <div className="rounded border border-border bg-card p-5 sm:p-6">
              <h3 className="font-semibold">Same workload, different cache policy</h3>
              <p className="mt-1 text-sm text-muted-foreground">Analytic multiply-add estimate for the same prompt and generated token count. FLOPs are not wall-clock speed.</p>
              <div className="mt-5 space-y-5">
                <FlopBar label="Cache on · prefill + incremental decode" value={estimate.cacheOnTotalFlops} maximum={maximumFlops} color="#2563eb" />
                <FlopBar label="Cache off · recompute each full prefix" value={estimate.uncachedTotalFlops} maximum={maximumFlops} color="#7c3aed" />
              </div>
              <div className="mt-5 grid gap-3 sm:grid-cols-2">
                <Metric label="Prefill estimate" value={`${formatInteger(estimate.prefillFlops)} FLOPs`} detail={`${config.promptTokens} prompt positions processed together`} />
                <Metric label="Cached decode estimate" value={`${formatInteger(estimate.cachedDecodeFlops)} FLOPs`} detail={`${Math.max(0, config.generatedTokens - 1)} incremental model steps after prefill`} />
              </div>
              <p className="mt-4 rounded bg-secondary/70 p-3 text-sm leading-6 text-muted-foreground">
                <strong className="text-foreground">Latency and tokens/second: unavailable.</strong> The calculator does not run a model or benchmark an accelerator. Real performance depends on kernels, memory bandwidth, batching, quantization, runtime, device, and scheduler.
              </p>
            </div>

            <div className="rounded border border-border bg-card p-5 sm:p-6">
              <h3 className="font-semibold">Raw payload by numeric format</h3>
              <p className="mt-1 text-sm text-muted-foreground">FP16 and BF16 use 16 bits per value in this arithmetic. INT4 assumes packed nibbles. Score storage below is hypothetical at the same raw width, not a claim about runtime accumulator precision.</p>
              <div className="mt-4 overflow-x-auto">
                <table className="w-full min-w-[540px] text-left text-sm">
                  <caption className="sr-only">Model parameter, key-value cache, and hypothetical attention score tensor payload estimates by raw bit width</caption>
                  <thead className="border-b border-border text-xs uppercase tracking-wide text-muted-foreground">
                    <tr><th scope="col" className="py-2 pr-4">Format</th><th scope="col" className="py-2 pr-4">Weights</th><th scope="col" className="py-2 pr-4">K/V cache</th><th scope="col" className="py-2">Naive score tensor</th></tr>
                  </thead>
                  <tbody>
                    {estimate.precisions.map((precision) => (
                      <tr key={precision.precision} className="border-b border-border/70 last:border-0">
                        <th scope="row" className="py-3 pr-4 font-semibold">{precision.label}</th>
                        <td className="py-3 pr-4 tabular-nums">{formatByteEstimate(precision.weightBytes)}</td>
                        <td className="py-3 pr-4 tabular-nums">{formatByteEstimate(precision.kvCacheBytes)}</td>
                        <td className="py-3 tabular-nums">{formatByteEstimate(precision.naiveAttentionScratchBytes)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="mt-3 text-xs leading-5 text-muted-foreground">
                Quantization scale/zero-point metadata, alignment, allocator fragmentation, temporary buffers, optimizer state, gradients, and backend-specific packing are excluded. No quality comparison is performed; smaller raw payload does not establish equivalent outputs.
              </p>
            </div>

            <div className="rounded border border-border bg-card p-5 sm:p-6">
              <h3 className="font-semibold">Attention scratch and tiling concept</h3>
              <div className="mt-3 grid gap-3 sm:grid-cols-2">
                <Metric label="Naive causal score entries" value={formatInteger(estimate.naiveAttentionScratchElements)} detail={`${config.batchSize} × ${config.queryHeads} × ${estimate.maxSequenceForCompute}² · largest full-prefix attention matrix`} />
                <Metric label="Causal query/key tiles" value={formatInteger(estimate.causalTileCount)} detail={`${Math.ceil(estimate.maxSequenceForCompute / config.tileSize)} block rows at tile width ${config.tileSize}`} />
              </div>
              <p className="mt-4 text-sm leading-6 text-muted-foreground">
                The triangular tile count is a schematic count for causal block pairs. It does not measure I/O, memory traffic, or speed, and does not implement FlashAttention. A tiled kernel can avoid materializing the full score matrix; this number alone is not a performance result.
              </p>
            </div>
          </section>
        </div>

        <details className="mt-8 rounded border border-border bg-card p-5 sm:p-6">
          <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas and assumptions</summary>
          <div className="mt-4 grid gap-6 text-sm leading-6 text-muted-foreground md:grid-cols-2">
            <div>
              <h3 className="font-semibold text-foreground">Cache and model memory</h3>
              <p className="mt-2">Head dimension = d / H. Cache shape is [2, L, B, Hkv, Sreserve, dhead], with the leading 2 for keys and values and Sreserve = prompt tokens + requested output tokens. Cache bytes = element count × bits / 8, rounded up for packed INT4.</p>
              <p className="mt-2">The model is a simplified decoder with no biases, FFN width = multiplier × d, and tied input/output token embeddings. Parameters per block = 2d² + 2d(Hkv·dhead) + 2d·dffn. The count omits normalization and positional parameters. Weight bytes multiply this count by the selected raw bits/value.</p>
              <p className="mt-2">KV values use the selected precision without quantization metadata. INT4 includes nibble packing in the ideal raw payload; scales, zero points, alignment, and backend formats are excluded.</p>
            </div>
            <div>
              <h3 className="font-semibold text-foreground">Operation counts</h3>
              <p className="mt-2">A multiply-add counts as two FLOPs. Per-token projections and FFN = 4d² + 4d·dKV + 4d·dFFN. Full-prefix causal attention adds 4dS² FLOPs per layer and batch item; one cached decode step adds 4dS. Softmax, normalization, sampling, logits, embeddings, kernel overhead, and scheduling are omitted.</p>
              <p className="mt-2">Prefill processes the prompt once. Cache-on decode then processes each generated token except the first, which prefill predicts, using one new query against the cached prefix. Cache-off recomputes each prefix from the start. Both counts use the same prompt and generation budget.</p>
              <p className="mt-2">The scratch estimate treats one full attention-score matrix at the longest computed prefix. Actual implementations may use fused/tiled attention, different dtypes, additional buffers, or lower memory through streaming.</p>
            </div>
          </div>
        </details>

        <section className="mt-8 rounded border border-border bg-secondary/50 p-4 text-sm leading-6 text-muted-foreground">
          <strong className="text-foreground">Provenance and limits:</strong> all figures come from the visible configuration and existing closed-form formulas, computed in a same-origin browser worker. No model, external provider, model download, network request, or device-memory probe is used. This lesson compares arithmetic and raw storage assumptions only; it does not report benchmark latency, peak memory, or quantization quality.
        </section>

        {estimateState?.configKey === configKey && <section aria-label="Save this estimate" className="mt-5 rounded border border-border bg-card p-4">
          <p className="mb-3 text-xs leading-5 text-muted-foreground">Saving stores the architecture settings and exact analytic estimates in this browser&apos;s local workspace. No model, device data, or provider request is involved.</p>
          <SaveGuestLabArtifactButton title="Inference efficiency" buildEnvelope={() => createRunArtifactEnvelope({
            run_id: estimateState.runId,
            module_id: "inference-efficiency",
            execution_mode: "live-local",
            created_at: estimateState.completedAt,
            engine_id: "JavaScriptEngine",
            provenance: estimateState.provenance,
            config_field: "config",
            payload: {
              config: { contentVersion: INFERENCE_EFFICIENCY_CONTENT_VERSION, ...config },
              result: serializeEfficiencyEstimate(estimateState.estimate),
            },
          })} />
        </section>}
      </div>
      <Footer />
    </main>
  );
}
