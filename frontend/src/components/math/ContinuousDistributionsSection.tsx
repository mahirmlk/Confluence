"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { JavaScriptRunCoordinator } from "@confluence/compute-core/javascript-run-coordinator";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import {
  CONTINUOUS_LIMITS,
  type ContinuousInspection,
  type ContinuousRequest,
} from "@confluence/math-core/continuous-core";

type Distribution = "normal" | "exponential";

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isContinuousInspection(value: unknown, request: ContinuousRequest): value is ContinuousInspection {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  const keys = ["distribution", "parameters", "a", "b", "probabilityBetween", "probabilityBelowA", "probabilityAboveB", "densityAtA", "densityAtB", "mean", "variance", "stdDev", "median", "q025", "q975", "modes", "curveX", "curvePdf"];
  if (Object.keys(result).length !== keys.length || keys.some((key) => !Object.hasOwn(result, key))) return false;
  if (result.distribution !== request.distribution || result.a !== request.a || result.b !== request.b) return false;
  if (!Array.isArray(result.curveX) || !Array.isArray(result.curvePdf)) return false;
  if (result.curveX.length !== CONTINUOUS_LIMITS.curvePoints || result.curvePdf.length !== CONTINUOUS_LIMITS.curvePoints) return false;
  if (!result.curveX.every(isFiniteNumber) || !result.curvePdf.every((entry) => isFiniteNumber(entry) && entry >= 0)) return false;
  const close = (actual: unknown, expected: number) => isFiniteNumber(actual)
    && Math.abs(actual - expected) <= 1e-6 * Math.max(1, Math.abs(expected));
  const parts = [result.probabilityBelowA, result.probabilityBetween, result.probabilityAboveB];
  if (!parts.every(isFiniteNumber)) return false;
  if (!close(parts.reduce((sum, entry) => sum + entry, 0), 1)) return false;
  if (!close(result.mean, request.distribution === "normal" ? request.mean : 1 / request.rate)) return false;
  if (!close(result.variance, request.distribution === "normal" ? request.stdDev ** 2 : 1 / request.rate ** 2)) return false;
  return Array.isArray(result.modes) && result.modes.every((mode) => isFiniteNumber(mode));
}

function NumberMetric({ label, value, description }: { label: string; value: string; description: string }) {
  return (
    <div className="rounded-lg border border-border bg-background p-3">
      <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">{label}</dt>
      <dd className="mt-1 font-mono text-lg tabular-nums text-foreground">{value}</dd>
      <p className="mt-1 text-xs leading-5 text-muted-foreground">{description}</p>
    </div>
  );
}

const NORMAL_PDF_TEX = "f(x) = \\dfrac{1}{\\sigma\\sqrt{2\\pi}}\\, e^{-(x-\\mu)^2/(2\\sigma^2)}";
const NORMAL_CDF_TEX = "P(a \\le X \\le b) = \\Phi\\!\\left(\\dfrac{b-\\mu}{\\sigma}\\right) - \\Phi\\!\\left(\\dfrac{a-\\mu}{\\sigma}\\right)";
const EXP_PDF_TEX = "f(x) = \\lambda e^{-\\lambda x}, \\quad x \\ge 0";
const EXP_CDF_TEX = "P(a \\le X \\le b) = e^{-\\lambda a} - e^{-\\lambda b}";

const CHART_W = 760;
const CHART_H = 300;
const CHART_LEFT = 56;
const CHART_RIGHT = 16;
const CHART_TOP = 18;
const CHART_BOTTOM = 44;

function PdfChart({ result }: { result: ContinuousInspection }) {
  const xMin = result.curveX[0];
  const xMax = result.curveX[result.curveX.length - 1];
  const yMax = Math.max(...result.curvePdf) * 1.08 || 1;
  const px = (x: number) => CHART_LEFT + ((x - xMin) / (xMax - xMin || 1)) * (CHART_W - CHART_LEFT - CHART_RIGHT);
  const py = (y: number) => CHART_TOP + (1 - y / yMax) * (CHART_H - CHART_TOP - CHART_BOTTOM);
  const baseline = py(0);
  const curvePath = result.curveX.map((x, i) => `${i === 0 ? "M" : "L"}${px(x).toFixed(1)},${py(result.curvePdf[i]).toFixed(1)}`).join(" ");
  const shadePoints = result.curveX
    .map((x, i) => ({ x, y: result.curvePdf[i] }))
    .filter((point) => point.x >= result.a && point.x <= result.b);
  const shadePath = shadePoints.length > 1
    ? `${shadePoints.map((point, i) => `${i === 0 ? "M" : "L"}${px(point.x).toFixed(1)},${py(point.y).toFixed(1)}`).join(" ")} L${px(shadePoints[shadePoints.length - 1].x).toFixed(1)},${baseline} L${px(shadePoints[0].x).toFixed(1)},${baseline} Z`
    : "";
  const label = result.distribution === "normal"
    ? `Normal probability density curve with the interval ${result.a} to ${result.b} shaded`
    : `Exponential probability density curve with the interval ${result.a} to ${result.b} shaded`;
  return (
    <figure aria-labelledby="continuous-pdf-caption">
      <svg viewBox={`0 0 ${CHART_W} ${CHART_H}`} className="h-auto w-full" role="img" aria-label={label}>
        <rect width={CHART_W} height={CHART_H} fill="var(--background)" />
        <line x1={CHART_LEFT} x2={CHART_W - CHART_RIGHT} y1={baseline} y2={baseline} stroke="currentColor" strokeOpacity="0.4" />
        {shadePath && <path d={shadePath} fill="var(--data-blue)" opacity="0.3" />}
        <path d={curvePath} fill="none" stroke="var(--data-blue)" strokeWidth="2.5" vectorEffect="non-scaling-stroke" />
        <line x1={px(result.a)} x2={px(result.a)} y1={py(result.densityAtA)} y2={baseline} stroke="var(--data-amber)" strokeWidth="1.5" strokeDasharray="4 3" />
        <line x1={px(result.b)} x2={px(result.b)} y1={py(result.densityAtB)} y2={baseline} stroke="var(--data-amber)" strokeWidth="1.5" strokeDasharray="4 3" />
        <text x={px(result.a)} y={baseline + 16} textAnchor="middle" fontSize="11" fill="var(--data-amber)">a={result.a}</text>
        <text x={px(result.b)} y={baseline + 16} textAnchor="middle" fontSize="11" fill="var(--data-amber)">b={result.b}</text>
        <text x={CHART_W / 2} y={CHART_H - 4} textAnchor="middle" fontSize="11" className="fill-muted-foreground">x</text>
        <text x={14} y={CHART_H / 2} textAnchor="middle" fontSize="11" className="fill-muted-foreground" transform={`rotate(-90 14 ${CHART_H / 2})`}>density f(x)</text>
      </svg>
      <figcaption id="continuous-pdf-caption" className="mt-2 text-xs text-muted-foreground">
        Exact PDF for the {result.distribution === "normal" ? "normal" : "exponential"} distribution; amber markers bound the shaded interval [a, b] whose area is P(a ≤ X ≤ b).
      </figcaption>
    </figure>
  );
}

export function ContinuousDistributionsSection() {
  const [distribution, setDistribution] = useState<Distribution>("normal");
  const [mean, setMean] = useState(0);
  const [stdDev, setStdDev] = useState(1);
  const [rate, setRate] = useState(0.5);
  const [normalA, setNormalA] = useState(-1);
  const [normalB, setNormalB] = useState(1);
  const [expA, setExpA] = useState(0);
  const [expB, setExpB] = useState(2);
  const [challengeChecked, setChallengeChecked] = useState(false);
  const [prediction, setPrediction] = useState<"above" | "below" | "equal" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const equationHtml = useMemo(() => ({
    normalPdf: katex.renderToString(NORMAL_PDF_TEX, { throwOnError: false }),
    normalCdf: katex.renderToString(NORMAL_CDF_TEX, { throwOnError: false }),
    expPdf: katex.renderToString(EXP_PDF_TEX, { throwOnError: false }),
    expCdf: katex.renderToString(EXP_CDF_TEX, { throwOnError: false }),
  }), []);
  const [computedResult, setComputedResult] = useState<ContinuousInspection | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{ runId: string; completedAt: string; source: string } | null>(null);
  const [computeError, setComputeError] = useState("");
  const [isComputing, setIsComputing] = useState(true);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    "continuous-distributions": () => new Worker(new URL("./continuous.worker.ts", import.meta.url), { type: "module", name: "confluence-continuous" }),
  });

  const request: ContinuousRequest = distribution === "normal"
    ? { distribution: "normal", mean, stdDev, a: normalA, b: normalB }
    : { distribution: "exponential", rate, a: expA, b: expB };
  const requestKey = JSON.stringify(request);
  const result = computedResult
    && computedResult.distribution === request.distribution
    && computedResult.a === request.a
    && computedResult.b === request.b
    && JSON.stringify(computedResult.parameters) === JSON.stringify(request.distribution === "normal" ? { mean, stdDev } : { rate })
    ? computedResult
    : null;

  useEffect(() => {
    let runId: string | null = null;
    let disposed = false;
    setComputedResult(null);
    setComputeEstimate(null);
    setRunMeta(null);
    setComputeError("");
    setIsComputing(true);
    const parsed = JSON.parse(requestKey) as ContinuousRequest;
    const timer = window.setTimeout(() => {
      if (disposed) return;
      const runner = coordinatorRef.current!;
      const started = runner.start<ContinuousInspection>("continuous-distributions", parsed as unknown as Record<string, unknown>, () => undefined, (estimate) => {
        if (!disposed) setComputeEstimate(estimate);
      });
      runId = started.runId;
      void started.promise.then(({ result: returned, provenance, completedAt }) => {
        if (disposed) return;
        if (provenance.algorithm !== "continuous-distributions" || !isContinuousInspection(returned, parsed)) {
          throw new Error("The local continuous-distribution worker returned a result that does not match these controls.");
        }
        setComputedResult(returned);
        setRunMeta({ runId: started.runId, completedAt, source: provenance.engine });
        setIsComputing(false);
      }).catch((error: unknown) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local continuous-distribution calculation failed.");
        setIsComputing(false);
      });
    }, 80);
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      if (runId) void coordinatorRef.current?.cancel(runId);
    };
  }, [requestKey]);

  const challengePassed = Boolean(result && result.probabilityBetween >= 0.8);
  const actualSide: "above" | "below" | "equal" | null = !result ? null
    : result.probabilityBetween > 0.5 ? "above" : result.probabilityBetween < 0.5 ? "below" : "equal";
  const predictionPassed = prediction !== null && actualSide !== null && prediction === actualSide;
  const touch = () => { setChallengeChecked(false); setPredictionChecked(false); };
  const downloadText = (filename: string, text: string, type: string) => {
    const url = URL.createObjectURL(new Blob([text], { type }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filename;
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const exportPython = () => {
    if (!result) return;
    const lines = result.distribution === "normal"
      ? [
        "# Recompute the current normal interval probability with the standard library and compare.",
        "import math",
        "",
        `mu, sigma, a, b = ${mean}, ${stdDev}, ${result.a}, ${result.b}`,
        "cdf = lambda x: 0.5 * (1 + math.erf((x - mu) / (sigma * math.sqrt(2))))",
        "p_between = cdf(b) - cdf(a)",
        `print(f"P(a<=X<=b)={p_between:.4f} (lesson computed: ${result.probabilityBetween.toFixed(4)})")`,
        `print(f"mean={mu:.4f} (lesson computed: ${result.mean.toFixed(4)})")`,
        "",
      ]
      : [
        "# Recompute the current exponential interval probability with the standard library and compare.",
        "import math",
        "",
        `rate, a, b = ${rate}, ${result.a}, ${result.b}`,
        "cdf = lambda x: 1 - math.exp(-rate * x)",
        "p_between = cdf(b) - cdf(a)",
        `print(f"P(a<=X<=b)={p_between:.4f} (lesson computed: ${result.probabilityBetween.toFixed(4)})")`,
        `print(f"mean={1 / rate:.4f} (lesson computed: {result.mean.toFixed(4)})")`,
        "",
      ];
    downloadText(`${result.distribution}-recompute.py`, lines.join("\n"), "text/x-python;charset=utf-8");
  };

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-4 sm:px-6 lg:px-8">
      <section aria-labelledby="continuous-title">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Mathematical foundations · continuous distributions</p>
        <h2 id="continuous-title" className="mt-2 text-3xl font-semibold tracking-tight">Normal and exponential: probability as area</h2>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">
          Continuous random variables do not have probability at exact points — probability lives in intervals, as area under the density curve. The normal distribution concentrates around its mean; the exponential models waiting times with a constant hazard. Both are computed here from closed-form CDFs, with no sampling involved.
        </p>
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="continuous-predict-title">
        <h3 id="continuous-predict-title" className="font-semibold">Predict before you drag</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the current interval [{request.a}, {request.b}], predict whether P(a ≤ X ≤ b) lies above or below 1/2 — then check against the exact computed area. Changing any control resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Interval probability prediction">
          {(["above", "below", "equal"] as const).map((option) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-primary/10" : ""}`}>{option === "equal" ? "exactly 1/2" : `${option} 1/2`}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && actualSide && (
          <p role="status" className="mt-2 text-sm">{predictionPassed
            ? `Correct: P(${result.a} ≤ X ≤ ${result.b}) = ${result.probabilityBetween.toFixed(4)} is ${actualSide} 1/2.`
            : `Not this time: P(${result.a} ≤ X ≤ ${result.b}) = ${result.probabilityBetween.toFixed(4)} (${actualSide} 1/2). The shaded area — not the peak height — is the probability.`}</p>
        )}
      </section>

      <div className="mt-8 grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="continuous-experiment-title">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div><h3 id="continuous-experiment-title" className="text-xl font-semibold">Change the distribution and interval</h3><p className="mt-1 text-sm text-muted-foreground">Exact probabilities recalculate in a local browser worker.</p>{computeEstimate && <div className="mt-2"><ComputeEstimateNote estimate={computeEstimate} /></div>}</div>
          </div>
          <fieldset className="mt-5">
            <legend className="text-sm font-medium">Distribution</legend>
            <div className="mt-2 grid grid-cols-2 gap-2" role="group" aria-label="Distribution family">
              <button type="button" aria-pressed={distribution === "normal"} onClick={() => { setDistribution("normal"); touch(); }} className={`rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring ${distribution === "normal" ? "bg-primary/10 font-semibold" : ""}`}>Normal</button>
              <button type="button" aria-pressed={distribution === "exponential"} onClick={() => { setDistribution("exponential"); touch(); }} className={`rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring ${distribution === "exponential" ? "bg-primary/10 font-semibold" : ""}`}>Exponential</button>
            </div>
          </fieldset>
          <div className="mt-5 space-y-4">
            {distribution === "normal" ? <>
              <label className="block text-sm">
                <span className="flex justify-between gap-3 text-muted-foreground"><span>Mean μ</span><output>{mean.toFixed(1)}</output></span>
                <input aria-label="Normal mean mu" type="range" min={-5} max={5} step={0.1} value={mean} onChange={(event) => { setMean(Number(Number(event.target.value).toFixed(1))); touch(); }} className="mt-2 w-full accent-blue-600" />
              </label>
              <label className="block text-sm">
                <span className="flex justify-between gap-3 text-muted-foreground"><span>Standard deviation σ</span><output>{stdDev.toFixed(1)}</output></span>
                <input aria-label="Normal standard deviation sigma" type="range" min={0.1} max={5} step={0.1} value={stdDev} onChange={(event) => { setStdDev(Number(Number(event.target.value).toFixed(1))); touch(); }} className="mt-2 w-full accent-blue-600" />
              </label>
            </> : (
              <label className="block text-sm">
                <span className="flex justify-between gap-3 text-muted-foreground"><span>Rate λ (events per unit time)</span><output>{rate.toFixed(1)}</output></span>
                <input aria-label="Exponential rate lambda" type="range" min={0.1} max={3} step={0.1} value={rate} onChange={(event) => { setRate(Number(Number(event.target.value).toFixed(1))); touch(); }} className="mt-2 w-full accent-blue-600" />
              </label>
            )}
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Interval lower bound a</span><output>{request.a}</output></span>
              {distribution === "normal" ? (
                <input aria-label="Interval lower bound a" type="range" min={-10} max={15} step={0.5} value={normalA} onChange={(event) => { const next = Number(event.target.value); setNormalA(next); setNormalB((current) => Math.max(current, next)); touch(); }} className="mt-2 w-full accent-blue-600" />
              ) : (
                <input aria-label="Interval lower bound a" type="range" min={0} max={10} step={0.5} value={expA} onChange={(event) => { const next = Number(event.target.value); setExpA(next); setExpB((current) => Math.max(current, next)); touch(); }} className="mt-2 w-full accent-blue-600" />
              )}
            </label>
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Interval upper bound b</span><output>{request.b}</output></span>
              {distribution === "normal" ? (
                <input aria-label="Interval upper bound b" type="range" min={-10} max={15} step={0.5} value={normalB} onChange={(event) => { const next = Number(event.target.value); setNormalB(next); setNormalA((current) => Math.min(current, next)); touch(); }} className="mt-2 w-full accent-blue-600" />
              ) : (
                <input aria-label="Interval upper bound b" type="range" min={0} max={15} step={0.5} value={expB} onChange={(event) => { const next = Number(event.target.value); setExpB(next); setExpA((current) => Math.min(current, next)); touch(); }} className="mt-2 w-full accent-blue-600" />
              )}
            </label>
          </div>
          <div className="mt-5 rounded-lg bg-secondary/60 p-4 text-sm leading-6">
            <h4 className="font-semibold">What to notice</h4>
            <p className="mt-1 text-muted-foreground">
              {!result
                ? isComputing ? "Computing this distribution in a local browser worker…" : computeError || "Waiting for a local result."
                : result.distribution === "normal"
                  ? `The curve peaks at the mean μ = ${result.mean.toFixed(2)} with height ${Math.max(...result.curvePdf).toFixed(3)}. The shaded [${result.a}, ${result.b}] interval holds ${result.probabilityBetween.toFixed(4)} of the area — about ${(result.probabilityBetween * 100).toFixed(1)}% of all values.`
                  : `The density is highest at 0 and decays at rate λ = ${rate}: half of all waiting times finish by the median ${result.median.toFixed(2)}, yet the mean is ${result.mean.toFixed(2)} because of the long right tail.`}
            </p>
          </div>
        </section>

        <section className="space-y-6" aria-labelledby="continuous-evidence-title">
          <div className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <h3 id="continuous-evidence-title" className="text-xl font-semibold">Exact probabilities</h3>
            <p className="mt-1 text-sm text-muted-foreground">Live local computation · closed-form CDFs, no random sampling.</p>
            {result && runMeta && <p className="mt-1 break-all text-xs text-muted-foreground">{runMeta.source} · run {runMeta.runId} · completed {runMeta.completedAt}</p>}
            {result ? <>
            <div className="mt-4"><PdfChart result={result} /></div>
            <dl className="mt-5 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              <NumberMetric label={`P(${result.a} ≤ X ≤ ${result.b})`} value={result.probabilityBetween.toFixed(4)} description="Shaded area under the density between a and b." />
              <NumberMetric label={`P(X ≤ ${result.a})`} value={result.probabilityBelowA.toFixed(4)} description="Left-tail probability below a." />
              <NumberMetric label={`P(X > ${result.b})`} value={result.probabilityAboveB.toFixed(4)} description="Right tail beyond b." />
              <NumberMetric label="Mean" value={result.mean.toFixed(4)} description={result.distribution === "normal" ? "Center μ of the density." : "Expected waiting time 1/λ."} />
              <NumberMetric label="Variance" value={result.variance.toFixed(4)} description={`Standard deviation ${result.stdDev.toFixed(4)}.`} />
              <NumberMetric label="Median / 95% interval" value={result.median.toFixed(2)} description={`Central 95% lies in [${result.q025.toFixed(2)}, ${result.q975.toFixed(2)}].`} />
            </dl>
            <div className="mt-5 overflow-x-auto rounded-lg border border-border">
              <table className="w-full min-w-[520px] text-left text-sm">
                <caption className="sr-only">Density values sampled from the curve</caption>
                <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">x</th><th className="px-3 py-2">Density f(x)</th></tr></thead>
                <tbody className="divide-y divide-border">
                  {result.curveX.filter((_, i) => i % 10 === 0 || i === result.curveX.length - 1).map((x) => {
                    const pdf = result.curvePdf[result.curveX.indexOf(x)];
                    return (
                      <tr key={x}>
                        <th scope="row" className="px-3 py-2 font-medium">{x.toFixed(2)}</th>
                        <td className="px-3 py-2 font-mono">{pdf.toFixed(6)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            {result && !isComputing && (
              <div className="mt-3 flex flex-wrap gap-2">
                <button type="button" onClick={exportPython} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export Python</button>
              </div>
            )}
            {result && runMeta && !isComputing && <SaveGuestLabArtifactButton title={result.distribution === "normal" ? "Normal probability" : "Exponential probability"} buildEnvelope={() => createRunArtifactEnvelope({
              run_id: runMeta.runId,
              module_id: "continuous-distributions",
              execution_mode: "live-local",
              created_at: runMeta.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: { engine: runMeta.source, algorithm: "continuous-distributions" },
              config_field: "config",
              payload: { config: request as unknown as Record<string, unknown>, result: result as unknown as Record<string, unknown> },
            })} />}
            </> : <p role={computeError ? "alert" : "status"} className="mt-4 text-sm text-muted-foreground">
              {isComputing ? "Computing this distribution in a local browser worker…" : computeError || "Waiting for a local result."}
            </p>}
          </div>

          <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="continuous-challenge-title">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
            <h3 id="continuous-challenge-title" className="mt-1 text-lg font-semibold">Capture at least 80% of the probability</h3>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">Widen the interval [a, b] (and adjust the distribution) until P(a ≤ X ≤ b) reaches at least 0.80. Notice how much wider than the median the interval must be — central mass is expensive in the tails.</p>
            <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result} className="mt-4 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check current settings</button>
            {challengeChecked && result && <p role="status" className="mt-3 text-sm">{challengePassed ? `Solved: P(${result.a} ≤ X ≤ ${result.b}) = ${result.probabilityBetween.toFixed(4)}.` : `Not yet: P(${result.a} ≤ X ≤ ${result.b}) = ${result.probabilityBetween.toFixed(4)}. Widen the interval — then check again.`}</p>}
          </section>

          <details className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas and assumptions</summary>
            <div className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
              <p><span role="math" aria-label="normal PDF" dangerouslySetInnerHTML={{ __html: equationHtml.normalPdf }} /> and <span role="math" aria-label="normal interval probability" dangerouslySetInnerHTML={{ __html: equationHtml.normalCdf }} />; exponential: <span role="math" aria-label="exponential PDF" dangerouslySetInnerHTML={{ __html: equationHtml.expPdf }} /> and <span role="math" aria-label="exponential interval probability" dangerouslySetInnerHTML={{ __html: equationHtml.expCdf }} />. The normal CDF uses the error function (Abramowitz–Stegun 7.1.26, |error| ≤ 1.5×10<sup>−7</sup>); quantiles invert it by bisection.</p>
              <details className="rounded-lg border border-border p-3">
                <summary className="cursor-pointer text-xs font-semibold text-foreground">Derivation (expandable): why area is probability, and the exponential median</summary>
                <p className="mt-2 text-xs leading-5">
                  For a continuous variable the density f is the derivative of the CDF F, so P(a ≤ X ≤ b) = F(b) − F(a) is literally the area under f between a and b — point probabilities P(X = x) are zero because a single point has no width. For the exponential, F(x) = 1 − e<sup>−λx</sup>; setting F(m) = 1/2 gives the median m = ln 2 / λ ≈ 0.693/λ, strictly below the mean 1/λ: the right-skewed tail pulls the mean past the median. The normal is symmetric, so mean = median = mode = μ, and its central 95% interval is μ ± 1.96σ.
                </p>
              </details>
              <p>Assumptions: for the normal, a symmetric bell-shaped law around μ with spread σ; for the exponential, a constant hazard λ (memoryless waiting times). Skewed, bounded, or drifting real data break these numbers even though the arithmetic is exact — check the setup before quoting an interval probability.</p>
            </div>
          </details>
        </section>
      </div>
    </div>
  );
}
