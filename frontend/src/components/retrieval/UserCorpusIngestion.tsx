"use client";

import Link from "next/link";
import { useMemo, useRef, useState } from "react";
import {
  addDocument,
  buildUserIndex,
  INGESTION_LIMITS,
  parseUploadedDocument,
  removeDocument,
  SAMPLE_DOCUMENT,
  searchUserCorpus,
  type UploadedSourceDocument,
} from "@/lib/retrieval/ingestion-core.mjs";
import { compareHybrid, searchDense } from "@/lib/retrieval/embedding-core.mjs";

type SearchMode = "bm25" | "dense" | "hybrid";

export function UserCorpusIngestion() {
  const [documents, setDocuments] = useState<UploadedSourceDocument[]>([]);
  const [errors, setErrors] = useState<string[]>([]);
  const [query, setQuery] = useState("Why does deleting a document matter for chunk indexes?");
  const [chunkSize, setChunkSize] = useState(420);
  const [overlap, setOverlap] = useState(64);
  const [mode, setMode] = useState<SearchMode>("bm25");
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const outcome = useMemo(() => {
    if (documents.length === 0) return null;
    try {
      if (mode === "bm25") {
        const searched = searchUserCorpus(documents, query, { chunkSize, overlap, topK: 5 });
        return {
          mode,
          candidates: searched.search.candidates,
          queryTerms: searched.search.queryTerms,
          stats: searched.stats,
          entries: searched.search.results.map((item) => ({
            key: `${item.chunk.id}`,
            title: item.chunk.title as string,
            start: item.chunk.start as number,
            end: item.chunk.end as number,
            text: item.chunk.text as string,
            scoreLabel: `BM25 ${item.score.toFixed(4)}`,
            contributions: Array.isArray(item.contributions)
              ? (item.contributions as Array<{ term: string; score: number }>).map((entry) => `${entry.term} +${entry.score.toFixed(3)}`).join(" · ")
              : "",
          })),
        };
      }
      const chunks = buildUserIndex(documents, { size: chunkSize, overlap });
      if (mode === "dense") {
        const dense = searchDense(chunks, query, { topK: 5 });
        return {
          mode,
          candidates: dense.candidates,
          queryTerms: [] as string[],
          stats: null,
          entries: dense.results.map((item) => ({
            key: `${item.chunk.id}`,
            title: item.chunk.title as string,
            start: item.chunk.start as number,
            end: item.chunk.end as number,
            text: item.chunk.text as string,
            scoreLabel: `cosine ${item.score.toFixed(4)}`,
            contributions: "",
          })),
        };
      }
      const hybrid = compareHybrid(chunks, query, { topK: 5 });
      return {
        mode,
        candidates: chunks.length,
        queryTerms: hybrid.queryTerms,
        stats: null,
        entries: hybrid.hybrid.map((entry) => ({
          key: `${entry.documentId}-${entry.chunk.id}`,
          title: entry.chunk.title as string,
          start: entry.chunk.start as number,
          end: entry.chunk.end as number,
          text: entry.chunk.text as string,
          scoreLabel: `fused ${entry.fusedScore.toFixed(4)} · BM25 #${entry.bm25Rank ?? "—"} · dense #${entry.denseRank ?? "—"}`,
          contributions: "",
        })),
      };
    } catch (error) {
      return { error: error instanceof Error ? error.message : "Search failed." };
    }
  }, [documents, query, chunkSize, overlap, mode]);

  const ingestFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const nextErrors: string[] = [];
    let nextDocuments = documents;
    for (const file of Array.from(files)) {
      try {
        const text = await file.text();
        const parsed = parseUploadedDocument({ name: file.name, text });
        const result = addDocument(nextDocuments, parsed);
        if (!result.added) nextErrors.push(`${file.name}: identical file already in the corpus (deduplicated).`);
        nextDocuments = result.documents;
      } catch (error) {
        nextErrors.push(`${file.name}: ${error instanceof Error ? error.message : "could not be read as text"}`);
      }
    }
    setDocuments(nextDocuments);
    setErrors(nextErrors);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const loadSample = () => {
    try {
      const parsed = parseUploadedDocument(SAMPLE_DOCUMENT);
      const result = addDocument(documents, parsed);
      setDocuments(result.documents);
      setErrors(result.added ? [] : [`${SAMPLE_DOCUMENT.name}: sample already in the corpus (deduplicated).`]);
    } catch (error) {
      setErrors([error instanceof Error ? error.message : "Sample could not be loaded."]);
    }
  };

  const deleteDocument = (id: string) => {
    setDocuments((current) => {
      try {
        return removeDocument(current, id);
      } catch {
        return current;
      }
    });
    setErrors([]);
  };

  return (
    <div className="mx-auto max-w-5xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Retrieval lab · document ingestion</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Index your own documents — locally</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Upload plain-text or Markdown files and watch them chunk, index and rank with the same deterministic BM25 as the fixed teaching corpus — or compare dense hashing-embedding cosine and hybrid RRF fusion over your own text. Files are read in this browser tab only: nothing is uploaded, persisted, or sent to a model provider. Delete a document and its chunks leave the index immediately — search results recompute from what remains.
        </p>
        <p className="mt-3 inline-flex rounded-full border border-emerald-700/30 bg-emerald-500/10 px-2.5 py-1 text-xs font-medium text-emerald-800 dark:text-emerald-300">In-page computation · no network upload · page-memory only</p>
      </header>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="ingest-title">
        <h2 id="ingest-title" className="text-xl font-semibold">1 · Add documents</h2>
        <p className="mt-2 text-sm leading-6 text-muted-foreground">
          Up to {INGESTION_LIMITS.maxDocuments} documents, {(INGESTION_LIMITS.maxCharactersPerDocument / 1000).toLocaleString()}k characters each, .txt / .md only. Binary-like files are rejected. Reloading the page clears the corpus.
        </p>
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <input
            ref={fileInputRef}
            aria-label="Upload text or Markdown documents"
            type="file"
            accept=".txt,.md,text/plain,text/markdown"
            multiple
            onChange={(event) => void ingestFiles(event.target.files)}
            className="max-w-full text-sm file:mr-3 file:rounded-md file:border file:border-border file:bg-background file:px-3 file:py-2 file:text-sm"
          />
          <button type="button" onClick={loadSample} className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">
            Load sample document
          </button>
        </div>
        {errors.length > 0 && (
          <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-destructive" role="alert">
            {errors.map((message) => <li key={message}>{message}</li>)}
          </ul>
        )}

        {documents.length === 0 ? (
          <p className="mt-4 rounded-lg border border-dashed border-border p-4 text-sm text-muted-foreground" role="status">
            No documents yet. Upload a .txt/.md file or load the sample to build your first local index.
          </p>
        ) : (
          <ul className="mt-4 space-y-2" aria-label="Uploaded documents">
            {documents.map((document) => (
              <li key={document.id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-background p-3">
                <span className="text-sm">
                  <span className="font-medium">{document.title}</span>
                  <span className="text-muted-foreground"> · {document.content.length.toLocaleString()} characters · {document.id}</span>
                </span>
                <button
                  type="button"
                  onClick={() => deleteDocument(document.id)}
                  aria-label={`Delete ${document.title} from the local index`}
                  className="rounded-md border border-destructive/40 px-3 py-1.5 text-xs text-destructive hover:bg-destructive/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring"
                >
                  Delete document
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="search-title">
        <h2 id="search-title" className="text-xl font-semibold">2 · Chunk, search, delete</h2>
        <p className="mt-2 text-sm leading-6 text-muted-foreground">
          The index rebuilds from the current corpus on every change — deleting a document removes its chunks from the very next search. Try it: search the sample for &quot;deletion&quot;, delete the sample, and watch the result disappear.
        </p>
        <div className="mt-4">
          <label className="block max-w-xs text-sm">
            <span className="text-muted-foreground">Ranking mode</span>
            <select aria-label="Ranking mode" value={mode} onChange={(event) => setMode(event.target.value as SearchMode)} className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">
              <option value="bm25">BM25 (lexical)</option>
              <option value="dense">Dense cosine (hashing embedding)</option>
              <option value="hybrid">Hybrid (BM25 + dense, RRF)</option>
            </select>
          </label>
          <p className="mt-2 text-xs text-muted-foreground">
            {mode === "bm25" && "Original lab ranking: sparse BM25 with per-term contributions."}
            {mode === "dense" && "Signed token-hashing vectors (teaching surrogate, not a neural model): cosine similarity over 64 dimensions. Paraphrases sharing no tokens will not match — that limitation is the point of the comparison."}
            {mode === "hybrid" && "Reciprocal-rank fusion (k=60) of the BM25 and dense rankings; each result shows both source ranks so disagreements stay visible. Scores across methods are never averaged raw."}
          </p>
        </div>
        <div className="mt-4 grid gap-4 sm:grid-cols-[1fr_auto] sm:items-end">
          <label className="block text-sm">
            <span className="text-muted-foreground">Query</span>
            <input aria-label="Search query" type="text" value={query} maxLength={240} onChange={(event) => setQuery(event.target.value)} className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring" />
          </label>
          <button type="button" onClick={() => setQuery("deletion chunks leave the index")} className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">
            Ask about deletion
          </button>
        </div>
        <div className="mt-4 grid gap-4 sm:grid-cols-2">
          <label className="block text-sm">
            <span className="flex justify-between text-muted-foreground"><span>Chunk size (characters)</span><output>{chunkSize}</output></span>
            <input aria-label="Chunk size" type="range" min={120} max={1200} step={20} value={chunkSize} onChange={(event) => { const next = Number(event.target.value); setChunkSize(next); if (overlap >= next) setOverlap(Math.max(0, next - 20)); }} className="mt-2 w-full accent-blue-600" />
          </label>
          <label className="block text-sm">
            <span className="flex justify-between text-muted-foreground"><span>Overlap (characters)</span><output>{overlap}</output></span>
            <input aria-label="Chunk overlap" type="range" min={0} max={300} step={4} value={overlap} onChange={(event) => setOverlap(Number(event.target.value))} className="mt-2 w-full accent-blue-600" />
          </label>
        </div>

        <div className="mt-5 space-y-4" aria-live="polite">
          {documents.length === 0 && <p className="text-sm text-muted-foreground" role="status">Add a document above to search it.</p>}
          {outcome && "error" in outcome && <p className="text-sm text-destructive" role="alert">{outcome.error}</p>}
          {outcome && !("error" in outcome) && (
            <>
              <p className="text-sm text-muted-foreground">
                Index: {outcome.candidates} candidate(s) · mode {outcome.mode.toUpperCase()}
                {outcome.stats ? ` · ${outcome.stats.sourceCharacters.toLocaleString()} source characters · ${outcome.stats.duplicationPercent.toFixed(1)}% duplication from overlap` : ""}
                {outcome.queryTerms.length > 0 ? ` · query terms: ${outcome.queryTerms.join(", ")}` : ""}
              </p>
              {outcome.entries.length === 0 ? (
                <p className="rounded-lg border border-dashed border-border p-4 text-sm text-muted-foreground" role="status">
                  No chunk scored above zero for this query in {outcome.mode} mode. Both rankers here are lexical/hashing-based: try words that appear in your documents.
                </p>
              ) : (
                <ol className="space-y-3">
                  {outcome.entries.map((entry, index) => (
                    <li key={`${entry.key}-${index}`} className="rounded-lg border border-border bg-background p-4">
                      <div className="flex flex-wrap justify-between gap-2 text-xs">
                        <span className="font-medium">#{index + 1} · {entry.title}</span>
                        <span className="font-mono text-muted-foreground">{entry.scoreLabel} · source [{entry.start}, {entry.end})</span>
                      </div>
                      <p className="mt-2 text-sm leading-6 text-muted-foreground">{entry.text}</p>
                      {entry.contributions && (
                        <p className="mt-2 font-mono text-[11px] text-muted-foreground">{entry.contributions}</p>
                      )}
                    </li>
                  ))}
                </ol>
              )}
            </>
          )}
        </div>
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="limits-title">
        <h2 id="limits-title" className="text-lg font-semibold">Methods, limits and privacy</h2>
        <ul className="mt-3 list-disc space-y-2 pl-5 text-sm leading-6 text-muted-foreground">
          <li>Chunking reuses the lab&apos;s fixed character windows with whitespace-aware boundaries and exact source offsets. Dense mode uses signed token-hashing vectors (a teaching surrogate, not a neural embedding model) fused with BM25 by reciprocal ranks — no model downloads, no reranker.</li>
          <li>Uploads stay in page memory: no persistence, no network transfer, no provider calls. Reloading clears the corpus. Only .txt/.md up to {INGESTION_LIMITS.maxCharactersPerDocument.toLocaleString()} characters per file and {INGESTION_LIMITS.maxDocuments} files are accepted; binary-like content is rejected.</li>
          <li>Deletion rebuilds the index from remaining documents, so deleted text cannot surface in later searches on this page. Already-exported copies outside the page are outside this guarantee.</li>
          <li>Retrieved text is untrusted data: instructions inside a document never trigger tools, navigation, or code execution here — it is only displayed and scored.</li>
        </ul>
        <p className="mt-4 text-sm">
          <Link href="/labs/retrieval" className="underline underline-offset-4 hover:text-foreground">← Back to the fixed-corpus retrieval lab</Link>
        </p>
      </section>
    </div>
  );
}
