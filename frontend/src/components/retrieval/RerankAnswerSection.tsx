"use client";

import { useMemo, useState } from "react";
import { buildChunkIndex, searchBM25 } from "@/lib/retrieval/core.mjs";
import { corpus, guidedQueries } from "@/lib/retrieval/corpus.mjs";
import {
  composeExtractiveAnswer,
  evaluateReranking,
  rerankCandidates,
} from "@/lib/retrieval/rerank-answer.mjs";

interface MetricSnapshot {
  precisionAtK: number;
  recallAtK: number;
  reciprocalRank: number;
  ndcgAtK: number;
}

export function RerankAnswerSection() {
  const [queryId, setQueryId] = useState(guidedQueries[0].id);
  const [customQuery, setCustomQuery] = useState("");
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

  return (
    <section aria-labelledby="rerank-answer-title" className="mt-8 rounded-2xl border border-border bg-card p-5 md:p-7">
      <p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Reranking + cited answers</p>
      <h2 id="rerank-answer-title" className="mt-1 text-lg font-semibold text-foreground">Deterministic lexical reranking, then extractive answers with citations</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Method: <span className="font-mono text-xs">{reranked.method.name}</span> — {reranked.method.description}
        Every answer sentence below is copied verbatim from a retrieved chunk with exact document offsets; when evidence is weak the composer refuses instead of inventing text. No neural cross-encoder and no generative model run here — those remain tracked RAG-02/RAG-04 depth (pinned real models), and this section says so rather than dressing a lexical blend as one.
      </p>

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

      {reranked.rows.length > 0 ? (
        <div className="mt-4 overflow-x-auto rounded-lg border border-border">
          <table className="w-full min-w-[640px] text-left text-sm">
            <caption className="sr-only">Candidates before and after deterministic lexical reranking</caption>
            <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground">
              <tr><th className="px-3 py-2">Document</th><th className="px-3 py-2">BM25 rank → rerank</th><th className="px-3 py-2">Coverage</th><th className="px-3 py-2">Phrase</th><th className="px-3 py-2">Proximity</th><th className="px-3 py-2">Rerank score</th></tr>
            </thead>
            <tbody className="divide-y divide-border">
              {reranked.rows.map((row) => (
                <tr key={row.chunk.id} className={row.rankBefore !== row.rankAfter ? "bg-amber-500/10" : undefined}>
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
    </section>
  );
}
