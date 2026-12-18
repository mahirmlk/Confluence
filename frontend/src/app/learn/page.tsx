"use client";

import Link from "next/link";
import { LearningPathsSection } from "./LearningPathsSection";
import { ConceptGraphSection } from "./ConceptGraphSection";
import { ChallengesSection } from "./ChallengesSection";
import { useEffect, useMemo, useState, type FormEvent } from "react";
import {
  LOGISTIC_LESSON_ID,
  SIGMOID_CHALLENGE,
  classifyAtThreshold,
  clearLessonProgress,
  createSigmoidArtifact,
  emptyLessonProgress,
  gradeSigmoidAnswer,
  makeSigmoidCurve,
  readLessonProgress,
  recordLessonAttempt,
  writeLessonProgress,
  type LessonProgress,
} from "@confluence/learn-core/sigmoid-lesson";

type Grade = ReturnType<typeof gradeSigmoidAnswer>;

function SigmoidFigure({ score, threshold }: { score: number; threshold: number }) {
  const curve = useMemo(() => makeSigmoidCurve(81), []);
  const current = classifyAtThreshold(score, threshold);
  const width = 640;
  const height = 320;
  const left = 48;
  const right = 20;
  const top = 22;
  const bottom = 42;
  const plotWidth = width - left - right;
  const plotHeight = height - top - bottom;
  const x = (value: number) => left + ((value + 8) / 16) * plotWidth;
  const y = (value: number) => top + (1 - value) * plotHeight;
  const path = curve.map((point, index) => `${index === 0 ? "M" : "L"}${x(point.score).toFixed(2)},${y(point.probability).toFixed(2)}`).join(" ");

  return (
    <figure className="space-y-3" aria-labelledby="sigmoid-figure-caption">
      <svg
        className="h-auto w-full text-foreground"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-labelledby="sigmoid-chart-title sigmoid-chart-description"
      >
        <title id="sigmoid-chart-title">Logistic probability as a function of score</title>
        <desc id="sigmoid-chart-description">
          The curve plots p equals one over one plus e to the negative z, from score minus eight to eight. The amber horizontal line is the selected threshold. The outlined point is the current score; its probability and decision are written below the chart.
        </desc>
        {[0, 0.25, 0.5, 0.75, 1].map((probability) => (
          <g key={probability}>
            <line x1={left} x2={width - right} y1={y(probability)} y2={y(probability)} stroke="currentColor" strokeOpacity={probability === 0.5 ? 0.22 : 0.1} />
            <text x={left - 10} y={y(probability) + 4} textAnchor="end" className="fill-muted-foreground" fontSize="11">{probability.toFixed(2)}</text>
          </g>
        ))}
        {[-8, -4, 0, 4, 8].map((value) => (
          <g key={value}>
            <line x1={x(value)} x2={x(value)} y1={top} y2={height - bottom} stroke="currentColor" strokeOpacity={value === 0 ? 0.22 : 0.1} />
            <text x={x(value)} y={height - 17} textAnchor="middle" className="fill-muted-foreground" fontSize="11">{value}</text>
          </g>
        ))}
        <line x1={left} x2={width - right} y1={y(threshold)} y2={y(threshold)} stroke="var(--data-amber)" strokeDasharray="6 5" strokeWidth="2" />
        <path d={path} fill="none" stroke="var(--data-blue)" strokeWidth="3" vectorEffect="non-scaling-stroke" />
        <circle cx={x(score)} cy={y(current.probability)} r="6" fill="var(--background)" stroke="var(--data-blue)" strokeWidth="3" vectorEffect="non-scaling-stroke" />
        <text x={width - right} y={y(threshold) - 7} textAnchor="end" fill="var(--data-amber)" fontSize="11">threshold {threshold.toFixed(2)}</text>
        <text x={width / 2} y={height - 2} textAnchor="middle" className="fill-muted-foreground" fontSize="12">Linear score z</text>
        <text x="14" y={height / 2} textAnchor="middle" className="fill-muted-foreground" fontSize="12" transform={`rotate(-90 14 ${height / 2})`}>Probability p</text>
      </svg>
      <figcaption id="sigmoid-figure-caption" className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted-foreground">
        <span><span aria-hidden="true" className="mr-1.5 inline-block h-0.5 w-4 align-middle bg-blue-600" />Computed sigmoid curve</span>
        <span><span aria-hidden="true" className="mr-1.5 inline-block h-0.5 w-4 align-middle border-t-2 border-dashed border-amber-600" />Decision threshold</span>
        <span>Shown as a static SVG; no motion is required to use it.</span>
      </figcaption>
      <div role="status" aria-live="polite" className="rounded-md border border-border bg-muted/30 p-3 text-sm">
        At score <strong>{score.toFixed(1)}</strong>, the model output is <strong>{current.probability.toFixed(4)}</strong>.
        {" "}With threshold <strong>{threshold.toFixed(2)}</strong>, the rule predicts class <strong>{current.predictedClass}</strong>.
      </div>
    </figure>
  );
}

function ProgressMessage({ status }: { status: string }) {
  if (status === "corrupt") {
    return <p role="alert" className="text-sm text-amber-800 dark:text-amber-300">Saved learning progress has an unsupported or invalid format. It will not be overwritten; clear it below to start fresh.</p>;
  }
  if (status === "unavailable") {
    return <p role="status" className="text-sm text-muted-foreground">Browser storage is unavailable. Progress is held in this page only.</p>;
  }
  return null;
}

export default function LearnPage() {
  const [score, setScore] = useState(0);
  const [threshold, setThreshold] = useState(0.5);
  const [answer, setAnswer] = useState("");
  const [grade, setGrade] = useState<Grade | null>(null);
  const [showHint, setShowHint] = useState(false);
  const [progress, setProgress] = useState<LessonProgress>(emptyLessonProgress);
  const [storageStatus, setStorageStatus] = useState("loading");

  useEffect(() => {
    try {
      const loaded = readLessonProgress(window.localStorage);
      setProgress(loaded.progress);
      setStorageStatus(loaded.status);
    } catch {
      setStorageStatus("unavailable");
    }
  }, []);

  const selected = classifyAtThreshold(score, threshold);
  const completed = progress.completedModules.includes(LOGISTIC_LESSON_ID);
  const priorAttempts = progress.attemptsByModule[LOGISTIC_LESSON_ID] ?? 0;

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const result = gradeSigmoidAnswer(answer);
    setGrade(result);
    if (!result.valid || storageStatus === "corrupt") return;
    const next = recordLessonAttempt(progress, result.correct);
    setProgress(next);
    try {
      const saved = writeLessonProgress(window.localStorage, next);
      setStorageStatus(saved ? "loaded" : "unavailable");
    } catch {
      setStorageStatus("unavailable");
    }
  };

  const handleClear = () => {
    if (!window.confirm("Clear this browser’s saved learning progress?")) return;
    try {
      const cleared = clearLessonProgress(window.localStorage);
      setProgress(emptyLessonProgress());
      setGrade(null);
      setAnswer("");
      setStorageStatus(cleared ? "empty" : "unavailable");
    } catch {
      setStorageStatus("unavailable");
    }
  };

  const selectPreset = (nextScore: number, nextThreshold = threshold) => {
    setScore(nextScore);
    setThreshold(nextThreshold);
  };

  const exportExperiment = () => {
    const artifact = createSigmoidArtifact(score, threshold);
    const url = URL.createObjectURL(new Blob([JSON.stringify(artifact, null, 2)], { type: "application/json" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "confluence-sigmoid-lesson.json";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <main className="min-h-screen bg-background text-foreground">
      <div className="mx-auto max-w-6xl space-y-8 px-4 py-8 md:px-8 md:py-12">
        <header className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <Link href="/resources" className="text-sm text-muted-foreground underline underline-offset-4 hover:text-foreground">← Back to learning resources</Link>
            <span className="rounded-full border border-border px-3 py-1.5 text-xs text-muted-foreground">Local lesson · no model call</span>
          </div>
          <div className="grid gap-6 md:grid-cols-[minmax(0,1fr)_260px] md:items-end">
            <div className="space-y-3">
              <p className="text-xs font-semibold uppercase tracking-[0.16em] text-muted-foreground">Foundations · 1 lesson</p>
              <h1 className="max-w-3xl text-4xl font-semibold tracking-tight md:text-6xl">From score to probability</h1>
              <p className="max-w-2xl text-base leading-7 text-muted-foreground">Follow a linear score through the logistic function, then see how a separate threshold turns that probability into a class decision.</p>
            </div>
            <aside className="rounded-lg border border-border bg-card p-4" aria-label="Learning progress">
              <p className="text-xs text-muted-foreground">Progress</p>
              <p className="mt-1 text-2xl font-semibold">{completed ? "1 / 1" : "0 / 1"}</p>
              <p className="mt-1 text-xs text-muted-foreground">{priorAttempts} challenge attempt{priorAttempts === 1 ? "" : "s"}</p>
              <div className="mt-3 h-1.5 rounded-full bg-muted" role="progressbar" aria-label="Lesson completion" aria-valuemin={0} aria-valuemax={1} aria-valuenow={completed ? 1 : 0}>
                <div className="h-full rounded-full transition-none" style={{ width: completed ? "100%" : "0%", backgroundColor: "var(--data-green)" }} />
              </div>
            </aside>
          </div>
          <ProgressMessage status={storageStatus} />
        </header>

        <LearningPathsSection />

        <ConceptGraphSection />

        <ChallengesSection />

        <nav aria-label="Lesson steps" className="grid gap-2 border-y border-border py-3 sm:grid-cols-4">
          {[
            ["01", "The score"], ["02", "The sigmoid"], ["03", "The threshold"], ["04", "Check your understanding"],
          ].map(([number, label]) => <a key={number} href={`#step-${number}`} className="rounded-md px-2 py-2 text-sm text-muted-foreground underline-offset-4 hover:text-foreground hover:underline"><span className="mr-2 font-mono text-xs">{number}</span>{label}</a>)}
        </nav>

        <section id="step-01" className="grid gap-5 scroll-mt-6 md:grid-cols-[180px_minmax(0,1fr)]">
          <div><p className="font-mono text-xs text-muted-foreground">01 / INTUITION</p><h2 className="mt-2 text-xl font-semibold">Start with a score</h2></div>
          <div className="space-y-3 text-sm leading-6">
            <p>Imagine a message-review system that combines a few signals into one score. A binary logistic model first combines input features into a real-valued score, often written <span className="font-mono">z = wᵀx + b</span>. The score can be any real number. It is not itself a probability.</p>
            <p>Move the score slider below. Positive scores map above 0.5, negative scores below 0.5, and zero maps to exactly 0.5 under the logistic function.</p>
            <p className="text-xs text-muted-foreground">The review example is only an intuition aid: this lesson has no message data, fitted weights, or trained classifier.</p>
          </div>
        </section>

        <section id="step-02" className="grid gap-5 scroll-mt-6 md:grid-cols-[180px_minmax(0,1fr)]">
          <div><p className="font-mono text-xs text-muted-foreground">02 / COMPUTE</p><h2 className="mt-2 text-xl font-semibold">Apply the sigmoid</h2></div>
          <div className="grid gap-6 rounded-xl border border-border bg-card p-4 md:p-6 lg:grid-cols-[minmax(0,1.15fr)_minmax(270px,0.85fr)]">
            <SigmoidFigure score={score} threshold={threshold} />
            <div className="space-y-6">
              <div className="rounded-lg bg-muted/40 p-4">
                <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Probability rule</p>
                <p className="mt-2 font-mono text-lg">p = σ(z) = 1 / (1 + e<sup>−z</sup>)</p>
                <p className="mt-2 text-xs leading-5 text-muted-foreground">This lesson computes the formula directly. It does not fit a model or estimate accuracy.</p>
              </div>
              <label htmlFor="score-slider" className="block text-sm font-medium">Linear score z <span className="font-mono text-muted-foreground">{score.toFixed(1)}</span></label>
              <input id="score-slider" type="range" min="-8" max="8" step="0.1" value={score} onChange={(event) => setScore(Number(event.target.value))} className="w-full accent-blue-600" aria-describedby="score-help" />
              <p id="score-help" className="-mt-4 text-xs text-muted-foreground">Keyboard: focus the slider, then use the arrow keys. Bounds are −8 to 8.</p>
              <div className="flex flex-wrap gap-2" aria-label="Score presets">
                <span className="self-center text-xs text-muted-foreground">Try a score:</span>
                {[-2, 0, 2].map((preset) => <button key={preset} type="button" onClick={() => selectPreset(preset)} aria-pressed={score === preset} className="rounded-md border border-border px-2.5 py-1.5 text-xs hover:bg-muted aria-pressed:border-primary">{preset > 0 ? "+" : ""}{preset}</button>)}
                <button type="button" onClick={() => selectPreset(0, 0.5)} className="rounded-md border border-border px-2.5 py-1.5 text-xs hover:bg-muted">Reset</button>
              </div>
              <label htmlFor="threshold-slider" className="block text-sm font-medium">Decision threshold <span className="font-mono text-muted-foreground">{threshold.toFixed(2)}</span></label>
              <input id="threshold-slider" type="range" min="0.05" max="0.95" step="0.01" value={threshold} onChange={(event) => setThreshold(Number(event.target.value))} className="w-full accent-amber-600" aria-describedby="threshold-help" />
              <p id="threshold-help" className="-mt-4 text-xs text-muted-foreground">If p ≥ threshold, predict class 1; otherwise predict class 0. Changing this threshold does not change p.</p>
              <dl className="grid grid-cols-2 gap-3 border-t border-border pt-4 text-sm">
                <div><dt className="text-xs text-muted-foreground">Computed probability</dt><dd className="mt-1 font-mono font-semibold">{selected.probability.toFixed(6)}</dd></div>
                <div><dt className="text-xs text-muted-foreground">Rule outcome</dt><dd className="mt-1 font-semibold">Class {selected.predictedClass}</dd></div>
              </dl>
              <div className="rounded-md border border-border p-3 text-xs leading-5" aria-label="What to notice">
                <p className="font-semibold">What to notice in this run</p>
                <p className="mt-1">The output is {selected.probability.toFixed(6)} for score {score.toFixed(1)}. The threshold is {threshold.toFixed(2)}, so the rule returns class {selected.predictedClass}. Moving the threshold leaves that output unchanged; it only changes the decision rule.</p>
              </div>
              <button type="button" onClick={exportExperiment} className="rounded-md border border-border px-3 py-2 text-sm hover:bg-muted">Export this calculation (JSON)</button>
            </div>
          </div>
        </section>

        <section id="step-03" className="grid gap-5 scroll-mt-6 md:grid-cols-[180px_minmax(0,1fr)]">
          <div><p className="font-mono text-xs text-muted-foreground">03 / DECIDE</p><h2 className="mt-2 text-xl font-semibold">Separate probability and decision</h2></div>
          <div className="space-y-3 text-sm leading-6">
            <p>The sigmoid maps a score to a number between 0 and 1. A decision threshold is a later rule: <span className="font-mono">ŷ = 1[p ≥ t]</span>. At the common threshold <span className="font-mono">t = 0.5</span>, the decision changes at <span className="font-mono">z = 0</span>.</p>
            <p>Moving the threshold changes which class is predicted, but it does not recalibrate the probability or prove that either decision is correct. No dataset, fitted weights, test labels, or performance claims are used in this formula lesson.</p>
          </div>
        </section>

        <section id="step-04" className="grid gap-5 scroll-mt-6 md:grid-cols-[180px_minmax(0,1fr)]">
          <div><p className="font-mono text-xs text-muted-foreground">04 / PRACTICE</p><h2 className="mt-2 text-xl font-semibold">Check your understanding</h2></div>
          <div className="rounded-xl border border-border bg-card p-5 md:p-7">
            <p className="text-sm leading-6">For the score <span className="font-mono">z = {SIGMOID_CHALLENGE.score}</span>, calculate <span className="font-mono">σ(z)</span> and enter the probability between 0 and 1. A tolerance of ±{SIGMOID_CHALLENGE.tolerance} allows for rounding.</p>
            <form onSubmit={handleSubmit} className="mt-5 flex flex-col gap-3 sm:flex-row sm:items-end">
              <div className="w-full max-w-xs">
                <label htmlFor="challenge-answer" className="mb-1.5 block text-sm font-medium">Your probability answer</label>
                <input id="challenge-answer" type="number" min="0" max="1" step="any" inputMode="decimal" value={answer} onChange={(event) => setAnswer(event.target.value)} className="w-full rounded-md border border-border bg-background px-3 py-2 font-mono text-sm" aria-describedby="challenge-hint" />
                <p id="challenge-hint" className="mt-1 text-xs text-muted-foreground">Enter a decimal from 0 to 1.</p>
              </div>
              <button type="submit" disabled={!answer.trim()} className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">Check answer</button>
            </form>
            <button type="button" onClick={() => setShowHint((value) => !value)} aria-expanded={showHint} className="mt-3 text-sm text-muted-foreground underline underline-offset-4 hover:text-foreground">{showHint ? "Hide hint" : "Show a hint"}</button>
            {showHint && <p className="mt-2 rounded-md bg-muted/40 p-3 text-sm">First estimate e<sup>−1</sup> (about 0.3679), then compute 1 divided by 1 plus that value. You can use the curve to check your result after submitting.</p>}
            {grade && <div className={`mt-5 rounded-lg border p-4 text-sm leading-6 ${grade.valid && grade.correct ? "border-emerald-700/30 bg-emerald-500/10" : "border-amber-700/30 bg-amber-500/10"}`} role="status" aria-live="polite">
              {!grade.valid ? <p>Please enter a finite probability between 0 and 1.</p> : grade.correct ? <p><strong>Correct.</strong> σ(1) = 1 / (1 + e⁻¹) ≈ {grade.expected.toFixed(6)}. The sigmoid compresses the score onto the probability scale.</p> : <p><strong>Not quite.</strong> σ(1) = 1 / (1 + e⁻¹) ≈ {grade.expected.toFixed(6)}. First compute e⁻¹, then divide 1 by 1 + that value.</p>}
              {grade.valid && <p className="mt-1 text-xs text-muted-foreground">Absolute difference: {grade.difference?.toFixed(6)}. The stored completion records only whether this answer fell within tolerance.</p>}
            </div>}
            <div className="mt-5 border-t border-border pt-4">
              <p className="text-xs text-muted-foreground">Progress stays in this browser under a versioned local schema. No account or server is used. Clear it at any time.</p>
              {storageStatus === "corrupt" && <button type="button" onClick={handleClear} className="mt-3 rounded-md border border-destructive/40 px-3 py-2 text-xs text-destructive">Clear invalid saved progress</button>}
              {storageStatus !== "corrupt" && storageStatus !== "unavailable" && priorAttempts > 0 && <button type="button" onClick={handleClear} className="mt-3 rounded-md border border-border px-3 py-2 text-xs text-muted-foreground hover:text-foreground">Clear lesson progress</button>}
              {storageStatus === "unavailable" && <span className="mt-2 block text-xs text-muted-foreground">You can still use the lesson; progress will be lost when this page closes.</span>}
            </div>
          </div>
        </section>

        <footer className="space-y-3 border-t border-border pt-5 text-xs leading-5 text-muted-foreground">
          <h2 className="font-semibold text-foreground">Sources and scope</h2>
          <ul className="space-y-1">
            <li><a className="underline underline-offset-4 hover:text-foreground" href="https://www.itl.nist.gov/div898/software/dataplot/refman2/ch8/logcdf.pdf" target="_blank" rel="noreferrer">NIST: logistic cumulative distribution function</a> — the displayed sigmoid expression.</li>
            <li><a className="underline underline-offset-4 hover:text-foreground" href="https://scikit-learn.org/1.6/modules/generated/sklearn.linear_model.LogisticRegression.html" target="_blank" rel="noreferrer">scikit-learn 1.6.1 LogisticRegression API</a> — classifier probability methods and implementation context.</li>
          </ul>
          <p>This lesson computes the mathematical sigmoid and a threshold rule. It is not a fitted estimator, and the output is not evidence of calibrated confidence or predictive performance.</p>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-border pt-3">
            <span>Content v1.0.0 · reviewed 29 Nov 2026</span>
            <Link href="/algorithms" className="underline underline-offset-4 hover:text-foreground">Next: explore fitted classifiers in the algorithm reference →</Link>
          </div>
        </footer>
      </div>
    </main>
  );
}
