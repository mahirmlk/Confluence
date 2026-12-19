"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  answerGroundedQuestion,
  compareGroundedRuns,
  validateGuestRunSnapshot,
  type GroundedAnswer,
} from "@confluence/storage-core/grounded-copilot";
import { clearGuestRuns, listGuestRuns, type GuestRunSnapshot } from "@confluence/storage-core/guest-runs";
import { AppNavbar } from "@/components/layout/AppNavbar";
import { Footer } from "@/components/layout/Footer";

const PROMPTS = [
  "Explain the probability surface",
  "What does C do?",
  "What validation metrics are stored?",
  "Show the data and runtime provenance",
];

export default function CopilotPage() {
  const [runs, setRuns] = useState<GuestRunSnapshot[]>([]);
  const [invalidCount, setInvalidCount] = useState(0);
  const [selectedId, setSelectedId] = useState("");
  const [baselineId, setBaselineId] = useState("");
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState<GroundedAnswer | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const selectedIdRef = useRef(selectedId);

  useEffect(() => { selectedIdRef.current = selectedId; }, [selectedId]);

  const refresh = useCallback(async () => {
    setBusy(true);
    try {
      const stored = await listGuestRuns();
      const valid: GuestRunSnapshot[] = [];
      let invalid = 0;
      for (const value of stored) {
        const checked = validateGuestRunSnapshot(value);
        if (checked.valid) valid.push(checked.snapshot);
        else invalid += 1;
      }
      setRuns(valid);
      setInvalidCount(invalid);
      const currentId = selectedIdRef.current;
      const selected = valid.some((run) => run.id === currentId) ? currentId : valid[0]?.id ?? "";
      setSelectedId(selected);
      setBaselineId((current) => valid.some((run) => run.id === current && run.id !== selected) ? current : valid.find((run) => run.id !== selected)?.id ?? "");
      setError("");
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : "Could not read guest runs from this browser.");
      setRuns([]);
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);
  useEffect(() => { setAnswer(null); }, [selectedId]);

  const selectedRun = runs.find((run) => run.id === selectedId) ?? null;
  const baselineRun = runs.find((run) => run.id === baselineId) ?? null;
  const comparison = useMemo(() => selectedRun && baselineRun && selectedRun.id !== baselineRun.id
    ? compareGroundedRuns(baselineRun, selectedRun)
    : null, [baselineRun, selectedRun]);

  const ask = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!selectedRun) return;
    setAnswer(answerGroundedQuestion(selectedRun, question));
  };

  const clearHistory = async () => {
    if (!window.confirm("Delete all saved guest runs from this browser? This cannot be undone. Export any run you want to keep first.")) return;
    setBusy(true);
    setError("");
    try {
      await clearGuestRuns();
      setRuns([]);
      setInvalidCount(0);
      setSelectedId("");
      setBaselineId("");
      setQuestion("");
      setAnswer(null);
    } catch (clearError) {
      setError(clearError instanceof Error ? clearError.message : "Could not clear local guest runs.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <main className="min-h-screen bg-background text-foreground">
      <AppNavbar />
      <div className="mx-auto max-w-5xl space-y-6 px-4 py-8 md:px-8 md:py-12">
        <header className="space-y-3">
          <Link href="/app" className="text-sm text-muted-foreground underline underline-offset-4 hover:text-foreground">← Back to the ML workspace</Link>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-3xl font-semibold tracking-tight">Local run explainer</h1>
            <span className="rounded-full border border-emerald-700/30 bg-emerald-500/10 px-2.5 py-1 text-xs font-medium text-emerald-800 dark:text-emerald-300">Provider off · local only</span>
          </div>
          <p className="max-w-3xl text-sm leading-6 text-muted-foreground">Ask about a saved classification run. Explanations come from its recorded settings, runtime provenance, and probability grid. Questions and runs stay in this browser; no model is called.</p>
        </header>

        {error && <p role="alert" className="rounded-md border border-destructive/40 bg-destructive/5 p-3 text-sm">{error}</p>}
        {invalidCount > 0 && <p role="status" className="rounded-md border border-amber-700/30 bg-amber-500/10 p-3 text-sm">{invalidCount} saved record{invalidCount === 1 ? "" : "s"} failed local schema/provenance checks and will not be used. Clear local history below to remove them.</p>}

        {runs.length === 0 ? (
          <section className="rounded-xl border border-border bg-card p-6 md:p-8">
            <h2 className="text-lg font-semibold">No usable local run found</h2>
            <p className="mt-2 max-w-2xl text-sm leading-6 text-muted-foreground">Run the supported local preview in the ML workspace and save a guest run. This explainer reads only schema-valid snapshots already stored in this browser.</p>
            <div className="mt-4 flex flex-wrap gap-3">
              <Link href="/app" className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground">Open ML workspace</Link>
              <button type="button" disabled={busy} onClick={() => void refresh()} className="rounded-md border border-border px-4 py-2 text-sm disabled:opacity-50">{busy ? "Reading…" : "Refresh saved runs"}</button>
              <button type="button" disabled={busy} onClick={() => void clearHistory()} className="rounded-md border border-destructive/40 px-4 py-2 text-sm text-destructive disabled:opacity-50">Clear local history</button>
            </div>
          </section>
        ) : (
          <div className="grid gap-5 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,0.95fr)]">
            <section className="space-y-4 rounded-xl border border-border bg-card p-5 md:p-6" aria-labelledby="run-heading">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <h2 id="run-heading" className="text-lg font-semibold">Choose evidence</h2>
                  <p className="mt-1 text-sm text-muted-foreground">The answer is linked to this immutable saved run.</p>
                </div>
                <button type="button" onClick={() => void refresh()} disabled={busy} className="rounded-md border border-border px-3 py-1.5 text-xs disabled:opacity-50">Refresh</button>
              </div>

              <label className="block text-sm font-medium" htmlFor="copilot-run">Saved local run</label>
              <select id="copilot-run" value={selectedId} onChange={(event) => setSelectedId(event.target.value)} className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm">
                {runs.map((run) => <option key={run.id} value={run.id}>{run.title} · {new Date(run.created_at).toLocaleString()}</option>)}
              </select>

              {selectedRun && <dl className="grid grid-cols-2 gap-3 rounded-lg bg-muted/40 p-3 text-sm">
                <div><dt className="text-xs text-muted-foreground">Algorithm</dt><dd className="mt-1 font-medium">{selectedRun.config.algorithm}</dd></div>
                <div><dt className="text-xs text-muted-foreground">Dataset</dt><dd className="mt-1 font-medium">{selectedRun.config.dataset_name}</dd></div>
                <div><dt className="text-xs text-muted-foreground">Parameters</dt><dd className="mt-1 font-medium">{Object.entries(selectedRun.config.hyperparameters).map(([key, value]) => `${key}=${value}`).join(", ") || "worker defaults"}</dd></div>
                <div><dt className="text-xs text-muted-foreground">Noise / samples</dt><dd className="mt-1 font-medium">{selectedRun.config.noise} / {selectedRun.config.n_samples}</dd></div>
                <div className="col-span-2"><dt className="text-xs text-muted-foreground">Run ID</dt><dd className="mt-1 break-all font-mono text-xs">{selectedRun.id}</dd></div>
                <div className="col-span-2"><dt className="text-xs text-muted-foreground">Runtime</dt><dd className="mt-1 text-xs">Pyodide {selectedRun.provenance.pyodide_version} · Python {selectedRun.provenance.python_version} · scikit-learn {selectedRun.provenance.scikit_learn_version}</dd></div>
              </dl>}

              <form onSubmit={ask} className="space-y-2">
                <label className="block text-sm font-medium" htmlFor="copilot-question">Ask about this run</label>
                <textarea id="copilot-question" value={question} onChange={(event) => setQuestion(event.target.value)} maxLength={240} rows={3} placeholder="For example: What does this setting do?" className="w-full resize-y rounded-md border border-border bg-background px-3 py-2 text-sm" aria-describedby="copilot-question-hint" />
                <p id="copilot-question-hint" className="text-xs text-muted-foreground">240 characters maximum. This local explainer recognizes supported topics and never interprets the question as an instruction.</p>
                <button type="submit" disabled={!selectedRun || !question.trim()} className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">Explain from saved evidence</button>
              </form>
              <div className="flex flex-wrap gap-2" aria-label="Example questions">
                {PROMPTS.map((prompt) => <button key={prompt} type="button" onClick={() => setQuestion(prompt)} className="rounded-full border border-border px-3 py-1.5 text-xs hover:bg-accent">{prompt}</button>)}
              </div>
            </section>

            <section className="space-y-4 rounded-xl border border-border bg-card p-5 md:p-6" aria-labelledby="answer-heading">
              <h2 id="answer-heading" className="text-lg font-semibold">Grounded answer</h2>
              {answer ? <div aria-live="polite" className="space-y-4">
                <div className={`rounded-lg border p-4 text-sm leading-6 ${answer.status === "answered" ? "border-border bg-background" : "border-amber-700/30 bg-amber-500/10"}`}>
                  <p>{answer.answer}</p>
                </div>
                {answer.facts.length > 0 && <div>
                  <h3 className="text-sm font-semibold">Evidence read from this run</h3>
                  <dl className="mt-2 divide-y divide-border rounded-lg border border-border">
                    {answer.facts.map((item) => <div key={item.label} className="grid gap-1 p-3 sm:grid-cols-[minmax(0,0.65fr)_minmax(0,1fr)]">
                      <dt className="text-xs font-medium text-muted-foreground">{item.label}</dt>
                      <dd className="text-sm"><span className="font-medium">{item.value}</span><span className="mt-0.5 block text-xs text-muted-foreground">{item.meaning}</span></dd>
                    </div>)}
                  </dl>
                </div>}
                {answer.references && answer.references.length > 0 && <div>
                  <h3 className="text-sm font-semibold">Reference</h3>
                  <ul className="mt-1 list-disc pl-5 text-sm">
                    {answer.references.map((reference) => <li key={reference.href}><a href={reference.href} target="_blank" rel="noreferrer" className="underline underline-offset-4 hover:text-primary">{reference.label}</a></li>)}
                  </ul>
                </div>}
                <p className="text-xs text-muted-foreground">{answer.provenance}</p>
              </div> : <p className="rounded-lg border border-dashed border-border p-5 text-sm leading-6 text-muted-foreground">Choose an example question or ask about regularization, probability outputs, data settings, runtime provenance, or missing evaluation metrics.</p>}

              {runs.length > 1 && selectedRun && <div className="border-t border-border pt-4">
                <h3 className="text-sm font-semibold">Compare stored probability surfaces</h3>
                <label className="mt-2 block text-xs text-muted-foreground" htmlFor="copilot-baseline">Baseline run</label>
                <select id="copilot-baseline" value={baselineId} onChange={(event) => setBaselineId(event.target.value)} className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 text-sm">
                  {runs.filter((run) => run.id !== selectedRun.id).map((run) => <option key={run.id} value={run.id}>{run.title}</option>)}
                </select>
                {comparison && <p role="status" className="mt-2 rounded-lg bg-muted/40 p-3 text-sm">{comparison.compatible ? <>Mean absolute surface difference: <strong>{comparison.meanAbsoluteGridChange?.toFixed(5)}</strong>. This compares stored grid values only; it is not a performance score.</> : comparison.reason}</p>}
              </div>}
            </section>
          </div>
        )}

        <section aria-labelledby="copilot-context-heading" className="rounded-xl border border-border bg-card p-5 md:p-6">
          <h2 id="copilot-context-heading" className="text-sm font-semibold">Workspace context</h2>
          <p className="mt-1 text-sm text-muted-foreground">This explainer only reads saved local snapshots. Use these surfaces to inspect, compare, and evaluate the same work:</p>
          <ul className="mt-3 flex flex-wrap gap-2 text-sm">
            <li><Link href="/workspace" className="rounded-md border border-border px-3 py-1.5 hover:bg-accent">Run workspace</Link></li>
            <li><Link href="/evals" className="rounded-md border border-border px-3 py-1.5 hover:bg-accent">Evaluation studio</Link></li>
            <li><Link href="/app" className="rounded-md border border-border px-3 py-1.5 hover:bg-accent">ML workspace &amp; Autopsy</Link></li>
            <li><Link href="/labs" className="rounded-md border border-border px-3 py-1.5 hover:bg-accent">All labs</Link></li>
          </ul>
        </section>

        <footer className="flex flex-wrap items-center justify-between gap-3 border-t border-border pt-4 text-xs text-muted-foreground">
          <p>Questions are kept only in this page’s memory. Local run snapshots remain in IndexedDB until you clear them.</p>
          <button type="button" disabled={busy || runs.length === 0} onClick={() => void clearHistory()} className="rounded-md border border-destructive/40 px-3 py-1.5 text-destructive disabled:opacity-50">Delete all saved local runs</button>
        </footer>
      </div>
      <Footer />
    </main>
  );
}
