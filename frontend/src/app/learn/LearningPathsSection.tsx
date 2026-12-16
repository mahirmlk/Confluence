"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import {
  LEARNING_PATHS,
  clearPathProgress,
  emptyPathProgress,
  pathProgress,
  readPathProgress,
  togglePathStep,
  writePathProgress,
  type PathProgressRecord,
} from "@confluence/learn-core/learning-paths";

export function LearningPathsSection() {
  const [progress, setProgress] = useState<PathProgressRecord>(() => emptyPathProgress());
  const [storageAvailable, setStorageAvailable] = useState(true);

  useEffect(() => {
    try {
      setProgress(readPathProgress(window.localStorage));
    } catch {
      setStorageAvailable(false);
    }
  }, []);

  const toggle = (stepId: string) => {
    const next = togglePathStep(progress, stepId);
    setProgress(next);
    try {
      if (!writePathProgress(window.localStorage, next)) setStorageAvailable(false);
    } catch {
      setStorageAvailable(false);
    }
  };

  const clear = () => {
    if (!window.confirm("Clear all learning-path step checkmarks in this browser?")) return;
    try {
      clearPathProgress(window.localStorage);
    } catch {
      setStorageAvailable(false);
    }
    setProgress(emptyPathProgress());
  };

  const anyDone = Object.keys(progress.completed).length > 0;

  return (
    <section aria-labelledby="learning-paths-title" className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.16em] text-muted-foreground">Guided paths · LEARN-01</p>
          <h2 id="learning-paths-title" className="mt-1 text-2xl font-semibold tracking-tight">Learning paths over shipped lessons, labs, and papers</h2>
          <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
            Six ordered paths (~31 steps) built only from surfaces that already ship. Paths never gate content — jump anywhere directly; checkmarks are a local progress aid stored in this browser, not a certification. The sigmoid lesson below keeps its own graded progress schema.
          </p>
        </div>
        {anyDone && (
          <button type="button" onClick={clear} className="rounded-md border border-border px-3 py-2 text-xs text-muted-foreground hover:text-foreground">
            Clear path checkmarks
          </button>
        )}
      </div>
      {!storageAvailable && (
        <p className="text-xs text-muted-foreground" role="status">Browser storage is unavailable; checkmarks will be lost when this page closes.</p>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        {LEARNING_PATHS.map((path) => {
          const summary = pathProgress(path, progress);
          return (
            <article key={path.id} className="rounded-xl border border-border bg-card p-4 md:p-5" aria-labelledby={`path-${path.id}-title`}>
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <h3 id={`path-${path.id}-title`} className="font-semibold">{path.title}</h3>
                  <p className="mt-1 text-xs leading-5 text-muted-foreground">{path.summary}</p>
                </div>
                <span className="rounded-full border border-border px-2 py-0.5 font-mono text-[11px] text-muted-foreground" role="status" aria-label={`${summary.done} of ${summary.total} steps complete`}>
                  {summary.done}/{summary.total} · {summary.percent}%
                </span>
              </div>
              <div className="mt-2 h-1.5 rounded-full bg-muted" role="progressbar" aria-label={`${path.title} completion`} aria-valuemin={0} aria-valuemax={summary.total} aria-valuenow={summary.done}>
                <div className="h-full rounded-full bg-primary transition-none" style={{ width: `${summary.percent}%` }} />
              </div>
              <ol className="mt-3 space-y-1">
                {path.steps.map((step, index) => {
                  const done = Boolean(progress.completed[step.id]);
                  const isNext = summary.nextStep?.id === step.id;
                  return (
                    <li key={step.id} className="flex items-start gap-2 rounded-md px-1 py-1 hover:bg-muted/50">
                      <input
                        type="checkbox"
                        id={`path-step-${step.id}`}
                        checked={done}
                        onChange={() => toggle(step.id)}
                        className="mt-1 accent-blue-600"
                        aria-label={`Mark step complete: ${step.title}`}
                      />
                      <div className="min-w-0">
                        <label htmlFor={`path-step-${step.id}`} className="cursor-pointer text-sm font-medium">
                          <span className="mr-1 font-mono text-xs text-muted-foreground">{index + 1}.</span>
                          <Link href={step.href} className="underline-offset-4 hover:underline">{step.title}</Link>
                          {isNext && <span className="ml-2 rounded-full bg-primary px-1.5 py-0.5 text-[10px] font-semibold text-primary-foreground">next</span>}
                          {done && <span className="ml-2 text-xs text-muted-foreground">done</span>}
                        </label>
                        <p className="text-xs leading-5 text-muted-foreground">{step.blurb} <span className="font-mono">({step.kind})</span></p>
                      </div>
                    </li>
                  );
                })}
              </ol>
            </article>
          );
        })}
      </div>
    </section>
  );
}
