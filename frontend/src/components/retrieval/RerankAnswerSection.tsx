"use client";

import { useEffect, useMemo, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { buildChunkIndex, searchBM25 } from "@confluence/retrieval-core/core";
import { corpus, guidedQueries } from "@confluence/retrieval-core/corpus";
import {
  composeExtractiveAnswer,
  evaluateReranking,
  rerankCandidates,
} from "@confluence/retrieval-core/rerank-answer";

const RERANK_TEX = "\\mathrm{rerank}=0.65\\left(0.5\\,\\mathrm{coverage}+0.3\\,\\mathrm{phrase}+0.2\\,\\mathrm{proximity}\\right)+0.35\\,\\mathrm{BM25}_{\\mathrm{norm}}";
const PROXIMITY_TEX = "\\mathrm{proximity}=\\frac{1}{1+\\ln\\left(1+\\mathrm{span}/100\\right)}";

interface MetricSnapshot {
  precisionAtK: number;
  recallAtK: number;
  reciprocalRank: number;
  ndcgAtK: number;
}

export function RerankAnswerSection() {
  const [queryId, setQueryId] = useState(guidedQueries[0].id);
  const [customQuery, setCustomQuery] = useState("");
  const [prediction, setPrediction] = useState<"improves" | "unchanged" | "worsens" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [showMovedOnly, setShowMovedOnly] = useState(false);
  const activeQuery = customQuery.trim() || guidedQueries.find((q) => q.id === queryId)?.query || "";
  const relevantIds = guidedQueries.find((q) => q.id === queryId)?.relevantDocumentIds ?? [];

  const outcome = useMemo(() => {
    const chunks = buildChunkIndex(corpus, {});
    const bm25 = searchBM25(chunks, activeQuery, { topK: 6 });
    const reranked = rerankCandidates(bm25.results, activeQuery, { topK: 6 });
    const evaluation = evaluateReranking(bm25.results, reranked.rows, relevantIds, 3) as {
      before: MetricSnapshot | null;
      after: MetricSnapshot | null;
    };
    const answer = composeExtractiveAnswer(reranked.rows, activeQuery);
    return { reranked, evaluation, answer };
  }, [activeQuery, relevantIds]);

  const { reranked, evaluation, answer } = outcome;

  useEffect(() => { setPredictionChecked(false); }, [activeQuery]);
  const equationHtml = useMemo(() => ({
    rerank: katex.renderToString(RERANK_TEX, { throwOnError: false }),
    proximity: katex.renderToString(PROXIMITY_TEX, { throwOnError: false }),
  }), []);
  const actualNdcgBand: "improves" | "unchanged" | "worsens" | null = !evaluation.before || !evaluation.after ? null
    : Math.abs(evaluation.after.ndcgAtK - evaluation.before.ndcgAtK) <= 1e-9 ? "unchanged"
      : evaluation.after.ndcgAtK > evaluation.before.ndcgAtK ? "improves" : "worsens";
  const exportPython = () => {
    const lines = [
      "# Verify the rerank blend ordering and metric deltas in plain Python.",
      "# title, rank_before, rank_after, coverage, phrase(0/1), proximity, rerank_score",
      `rows = [${reranked.rows.map((row) => `("${row.chunk.title.replaceAll('"', "'")}", ${row.rankBefore}, ${row.rankAfter}, ${row.coverage.toFixed(4)}, ${row.phraseMatch ? 1 : 0}, ${row.proximity.toFixed(4)}, ${row.rerankScore.toFixed(4)})`).join(", ")}]`,
      "for title, before, after, coverage, phrase, proximity, score in rows:",
      "    lexical = 0.5 * coverage + 0.3 * phrase + 0.2 * proximity",
      "    normalized_bm25 = (score - 0.65 * lexical) / 0.35",
      `    print(f"{title}: implied normalized BM25={normalized_bm25:.4f}")`,
      "ordered = [r[2] for r in sorted(rows, key=lambda r: -r[6])]",
      "print(f\"rerank order consistent: {ordered == sorted(ordered)}\")",
    ];
    if (evaluation.before && evaluation.after) {
      lines.push(`print(f"nDCG@3 BM25={evaluation.before.ndcgAtK.toFixed(3)} -> reranked={evaluation.after.ndcgAtK.toFixed(3)}")`);
    }
    lines.push("");
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "rerank-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  return (
    <section aria-labelledby="rerank-answer-title" className="mt-8 rounded-2xl border border-border bg-card p-5 md:p-7">
      <p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Reranking + cited answers</p>
      <h2 id="rerank-answer-title" className="mt-1 text-lg font-semibold text-foreground">Deterministic lexical reranking, then extractive answers with citations</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Method: <span className="font-mono text-xs">{reranked.method.name}</span> — {reranked.method.description}
        Every answer sentence below is copied verbatim from a retrieved chunk with exact document offsets; when evidence is weak the composer refuses instead of inventing text. No neural cross-encoder and no generative model run here — those remain tracked RAG-02/RAG-04 depth (pinned real models), and this section says so rather than dressing a lexical blend as one.
      </p>
      <p className="mt-2 overflow-x-auto text-sm leading-7"><span role="math" aria-label="rerank blend" dangerouslySetInnerHTML={{ __html: equationHtml.rerank }} /> · <span role="math" aria-label="proximity" dangerouslySetInnerHTML={{ __html: equationHtml.proximity }} /></p>

      <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-labelledby="rerank-predict-title">
        <h3 id="rerank-predict-title" className="text-sm font-semibold">Predict before you rerank</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the active query, predict what lexical reranking does to labeled-fixture nDCG@3: improves it, leaves it unchanged, or worsens it. The check grades against the measured before/after nDCG below (guided queries only — custom queries carry no labels). Changing the query resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="nDCG prediction">
          {([["improves", "nDCG improves"], ["unchanged", "nDCG unchanged"], ["worsens", "nDCG worsens"]] as const).map(([option, label]) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-full border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-secondary" : ""}`}>{label}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !evaluation.before || !evaluation.after} className="rounded-full bg-foreground px-4 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && evaluation.before && evaluation.after && actualNdcgBand && (
          <p role="status" className="mt-2 text-sm">{prediction === actualNdcgBand
            ? `Correct: nDCG@3 ${actualNdcgBand} (${evaluation.before.ndcgAtK.toFixed(3)} → ${evaluation.after.ndcgAtK.toFixed(3)}).`
            : `Not this time: nDCG@3 ${actualNdcgBand} (${evaluation.before.ndcgAtK.toFixed(3)} → ${evaluation.after.ndcgAtK.toFixed(3)}). Read the moved rows — coverage/phrase gains only help nDCG when they promote labeled sources.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Retrieve top-6 by BM25</strong> — the candidate pool reranking may reorder.</li>
          <li><strong className="text-foreground">2. Rerank lexically</strong> — coverage, exact phrase, and proximity blend with normalized BM25.</li>
          <li><strong className="text-foreground">3. Compose or refuse</strong> — verbatim sentences with citations, or an explicit refusal below the coverage floor.</li>
        </ol>
      </div>

      <div className="mt-4 flex flex-wrap items-end gap-3">
        <label className="text-sm">
          <span className="text-muted-foreground">Guided query</span>
          <select aria-label="Rerank guided query" value={queryId} onChange={(event) => { setQueryId(event.target.value); setCustomQuery(""); }} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            {guidedQueries.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
          </select>
        </label>
        <label className="min-w-64 flex-1 text-sm">
          <span className="text-muted-foreground">Or your own query</span>
          <input aria-label="Rerank custom query" type="text" value={customQuery} onChange={(event) => setCustomQuery(event.target.value)} placeholder="Try: quantum chromodynamics lattice gauge theory" className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring" />
        </label>
      </div>
      <p className="mt-1 text-xs text-muted-foreground">Active query: “{activeQuery}” · terms: [{reranked.queryTerms.join(", ")}]</p>

      <div className="mt-4 flex flex-wrap items-center gap-2 text-xs text-muted-foreground" role="group" aria-label="Rerank table highlighting and export">
        <button type="button" aria-pressed={showMovedOnly} onClick={() => setShowMovedOnly((current) => !current)} className={`rounded-full border border-border px-3 py-1.5 font-medium hover:bg-secondary ${showMovedOnly ? "bg-amber-500/15 text-foreground" : ""}`}>moved only</button>
        <button type="button" onClick={exportPython} className="rounded-full border border-border px-3 py-1.5 font-medium hover:bg-secondary">Export Python</button>
      </div>

      {reranked.rows.length > 0 ? (
        <div className="mt-4 overflow-x-auto rounded-lg border border-border">
          <table className="w-full min-w-[640px] text-left text-sm">
            <caption className="sr-only">Candidates before and after deterministic lexical reranking</caption>
            <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground">
              <tr><th className="px-3 py-2">Document</th><th className="px-3 py-2">BM25 rank → rerank</th><th className="px-3 py-2">Coverage</th><th className="px-3 py-2">Phrase</th><th className="px-3 py-2">Proximity</th><th className="px-3 py-2">Rerank score</th></tr>
            </thead>
            <tbody className="divide-y divide-border">
              {reranked.rows.map((row) => (
                <tr key={row.chunk.id} style={showMovedOnly && row.rankBefore === row.rankAfter ? { opacity: 0.35 } : undefined} className={row.rankBefore !== row.rankAfter ? "bg-amber-500/10" : undefined}>
                  <th scope="row" className="px-3 py-2 font-medium">{row.chunk.title}{row.rankBefore !== row.rankAfter ? <span className="ml-2 text-[10px] font-semibold text-amber-700 dark:text-amber-300">moved</span> : null}</th>
                  <td className="px-3 py-2 font-mono">#{row.rankBefore} → #{row.rankAfter}</td>
                  <td className="px-3 py-2 font-mono">{(row.coverage * 100).toFixed(0)}%</td>
                  <td className="px-3 py-2">{row.phraseMatch ? "exact" : "—"}</td>
                  <td className="px-3 py-2 font-mono">{row.proximity.toFixed(2)}</td>
                  <td className="px-3 py-2 font-mono">{row.rerankScore.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="mt-4 text-sm text-muted-foreground" role="status">No candidates matched this query.</p>
      )}

      {evaluation.before && evaluation.after && (
        <p className="mt-3 text-xs text-muted-foreground" role="status">
          Labeled-fixture metrics @3 — BM25: recall {(evaluation.before.recallAtK * 100).toFixed(0)}%, nDCG {evaluation.before.ndcgAtK.toFixed(3)} · after reranking: recall {(evaluation.after.recallAtK * 100).toFixed(0)}%, nDCG {evaluation.after.ndcgAtK.toFixed(3)}. Reranking can also leave order unchanged; stable metrics are reported as-is.
        </p>
      )}
      <details className="mt-3 rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
        <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): what each rerank signal adds, and when the composer must refuse</summary>
        <p className="mt-2">
          BM25 already rewards term frequency tempered by document length, but it is blind to three things this blend adds. Coverage (matched query terms ÷ all query terms) rewards chunks that mention every aspect of the query, not just one term repeatedly. Exact-phrase presence is a binary bonus for the query appearing verbatim — a strong relevance cue BM25 cannot see. Proximity, 1/(1+ln(1+span/100)) over the span covering the matched terms, rewards terms occurring close together rather than scattered across a long chunk. The lexical subtotal (0.5/0.3/0.2) is then blended 65/35 with normalized BM25 so reranking reorders the pool without discarding the original signal; ties break by BM25 rank for determinism. Finally, composition is gated: if the best candidate covers under 34% of query terms, the composer refuses with an insufficient-evidence status instead of stitching fragments into a fluent invention — calibrated abstention, not a lower-quality answer.
        </p>
      </details>

      <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-live="polite">
        <h3 className="text-sm font-semibold">Extractive answer</h3>
        {answer.status === "answered-extractive" && answer.answer ? (
          <>
            <p className="mt-2 text-sm leading-6">{answer.answer}</p>
            <ol className="mt-3 space-y-1 text-xs text-muted-foreground" aria-label="Citations">
              {answer.citations.map((citation) => (
                <li key={citation.index}>[{citation.index}] “{citation.title}” · document offsets {citation.start}–{citation.end} (chunk {citation.chunkId})</li>
              ))}
            </ol>
          </>
        ) : (
          <p className="mt-2 text-sm text-destructive" role="status">Insufficient evidence — refusing to compose an answer. {answer.reason}</p>
        )}
        <p className="mt-2 text-xs text-muted-foreground">{answer.reason}</p>
      </div>

      <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the rerank/answer subsection: KaTeX blend/proximity formulas, nDCG-delta prediction, step strip, expandable signal/refusal derivation, moved-only highlighting, Python blend check) · live computation uses only the current browser page. Next in the lab sequence: <a className="underline underline-offset-2" href="/labs/retrieval/ingestion">index your own documents</a>.</p>
    </section>
  );
}
