"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import {
  addDocument,
  buildUserIndex,
  INGESTION_LIMITS,
  parseUploadedDocument,
  removeDocument,
  SAMPLE_DOCUMENT,
  searchUserCorpus,
  type UploadedSourceDocument,
} from "@confluence/retrieval-core/ingestion-core";
import { compareHybrid, searchDense } from "@confluence/retrieval-core/embedding-core";

type SearchMode = "bm25" | "dense" | "hybrid";

const BM25_TEX = "\\mathrm{score}(q,d)=\\sum_t \\mathrm{IDF}(t)\\,\\frac{\\mathrm{tf}(t,d)(k_1+1)}{\\mathrm{tf}(t,d)+k_1\\left(1-b+b\\,|d|/\\mathrm{avgdl}\\right)}";
const COSINE_TEX = "\\cos(u,v)=\\frac{u\\cdot v}{\\|u\\|\\,\\|v\\|}";
const RRF_TEX = "\\mathrm{score}_{\\mathrm{RRF}}(d)=\\sum_i\\frac{1}{60+\\mathrm{rank}_i(d)}";

function HighlightedText({ text, terms, enabled }: { text: string; terms: string[]; enabled: boolean }) {
  if (!enabled || terms.length === 0) return <>{text}</>;
  const pattern = new RegExp(`(${terms.map((term) => term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`, "giu");
  const parts = text.split(pattern);
  return <>{parts.map((part, index) => (terms.some((term) => part.toLowerCase() === term.toLowerCase()) ? <mark key={index} className="rounded bg-amber-200/70 px-0.5 text-stone-900 dark:bg-amber-300/30 dark:text-inherit">{part}</mark> : <span key={index}>{part}</span>))}</>;
}

export function UserCorpusIngestion() {
  const [documents, setDocuments] = useState<UploadedSourceDocument[]>([]);
  const [errors, setErrors] = useState<string[]>([]);
  const [query, setQuery] = useState("Why does deleting a document matter for chunk indexes?");
  const [chunkSize, setChunkSize] = useState(420);
  const [overlap, setOverlap] = useState(64);
  const [mode, setMode] = useState<SearchMode>("bm25");
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [predDocId, setPredDocId] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<"vanishes" | "lingers" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [deletedDocTitle, setDeletedDocTitle] = useState<string | null>(null);
  const [highlightTerms, setHighlightTerms] = useState(true);
  useEffect(() => {
    if (documents.length > 0 && (!predDocId || !documents.some((document) => document.id === predDocId))) {
      setPredDocId(documents[0].id);
    }
  }, [documents, predDocId]);
  useEffect(() => { setPredictionChecked(false); }, [query, mode, chunkSize, overlap, predDocId]);
  const equationHtml = useMemo(() => ({
    bm25: katex.renderToString(BM25_TEX, { throwOnError: false }),
    cosine: katex.renderToString(COSINE_TEX, { throwOnError: false }),
    rrf: katex.renderToString(RRF_TEX, { throwOnError: false }),
  }), []);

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

  const actualDeletionOutcome: "vanishes" | "lingers" | null = !deletedDocTitle || !outcome || "error" in outcome ? null
    : outcome.entries.some((entry) => entry.title === deletedDocTitle) ? "lingers" : "vanishes";
  const exportPython = () => {
    if (!outcome || "error" in outcome) return;
    const lines = [
      "# Verify the current index snapshot invariants in plain Python.",
      `documents = [${documents.map((document) => `("${document.id}", "${document.title.replaceAll('"', "'")}", ${document.content.length})`).join(", ")}]`,
      `entries = [${outcome.entries.map((entry) => `("${entry.title.replaceAll('"', "'")}", ${entry.start}, ${entry.end})`).join(", ")}]`,
      "titles = {title for _, title, _ in documents}",
      "lengths = {title: size for _, title, size in documents}",
      "assert all(title in titles for title, _, _ in entries), 'entry from deleted/unknown document'",
      "assert all(0 <= start < end <= lengths[title] for title, start, end in entries), 'offsets outside source'",
      `print(f"index snapshot ok: {len(entries)} entries over {len(documents)} documents")`,
      deletedDocTitle ? `print(f"deleted-title check for {deletedDocTitle!r}: present={any(t == {deletedDocTitle!r} for t, _, _ in entries)}")` : "# no deletion recorded in this session",
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "ingestion-index-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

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
    if (id === predDocId) {
      const target = documents.find((document) => document.id === id);
      setDeletedDocTitle(target?.title ?? id);
    }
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

        <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-labelledby="ingest-predict-title">
          <h3 id="ingest-predict-title" className="text-sm font-semibold">Predict before you delete</h3>
          <p className="mt-1 text-sm leading-6 text-muted-foreground">
            {documents.length > 0
              ? <>Pick a document, predict what deletion does to the very next search, then delete it from the list in section 1 and check. Changing the query, mode, or chunking resets your prediction.</>
              : "Add a document above first — then predict whether deleting it removes its chunks from the very next search instantly, or lets them linger until reload."}
          </p>
          {documents.length > 0 && (
            <>
              <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Deletion prediction">
                <label className="text-sm text-muted-foreground">Document
                  <select aria-label="Prediction target document" value={predDocId ?? ""} onChange={(event) => setPredDocId(event.target.value)} className="ml-2 rounded-md border border-border bg-background px-2 py-1.5 text-foreground">
                    {documents.map((document) => <option key={document.id} value={document.id}>{document.title}</option>)}
                  </select>
                </label>
                <button type="button" aria-pressed={prediction === "vanishes"} onClick={() => { setPrediction("vanishes"); setPredictionChecked(false); }} className={`rounded-full border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === "vanishes" ? "bg-secondary" : ""}`}>chunks vanish immediately</button>
                <button type="button" aria-pressed={prediction === "lingers"} onClick={() => { setPrediction("lingers"); setPredictionChecked(false); }} className={`rounded-full border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === "lingers" ? "bg-secondary" : ""}`}>chunks linger until reload</button>
                <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !deletedDocTitle || !actualDeletionOutcome} className="rounded-full bg-foreground px-4 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
              </div>
              {predictionChecked && deletedDocTitle && actualDeletionOutcome && (
                <p role="status" className="mt-2 text-sm">{prediction === actualDeletionOutcome
                  ? `Correct: after deleting “${deletedDocTitle}”, its chunks ${actualDeletionOutcome === "vanishes" ? "are absent from the rebuilt index" : "still appear"} — the index is a pure function of the current corpus.`
                  : `Not this time: after deleting “${deletedDocTitle}”, the outcome is “${actualDeletionOutcome}”. The index rebuilds from remaining documents on every change; there is no incremental cache to go stale.`}</p>
              )}
              {!deletedDocTitle && <p className="mt-2 text-xs text-muted-foreground">Delete the predicted document (section 1) to enable grading against the rebuilt index.</p>}
            </>
          )}
          <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
            <li><strong className="text-foreground">1. Add documents</strong> — upload or load the sample; duplicates are rejected.</li>
            <li><strong className="text-foreground">2. Chunk and search</strong> — pick BM25, dense cosine, or hybrid RRF over your text.</li>
            <li><strong className="text-foreground">3. Delete and verify</strong> — the rebuilt index must lose the deleted chunks instantly.</li>
          </ol>
        </div>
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
          <p className="mt-1 overflow-x-auto text-sm" role="math" aria-label={`${mode} scoring formula`} dangerouslySetInnerHTML={{ __html: mode === "bm25" ? equationHtml.bm25 : mode === "dense" ? equationHtml.cosine : equationHtml.rrf }} />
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
              <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground" role="group" aria-label="Result highlighting and export">
                <button type="button" aria-pressed={highlightTerms} onClick={() => setHighlightTerms((current) => !current)} className={`rounded-full border border-border px-3 py-1.5 font-medium hover:bg-secondary ${highlightTerms ? "bg-amber-200/60 text-stone-900 dark:bg-amber-300/20" : ""}`}>query terms</button>
                <button type="button" onClick={exportPython} className="rounded-full border border-border px-3 py-1.5 font-medium hover:bg-secondary">Export Python</button>
              </div>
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
                      <p className="mt-2 text-sm leading-6 text-muted-foreground"><HighlightedText text={entry.text} terms={outcome.queryTerms} enabled={highlightTerms} /></p>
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
        <details className="mt-4 rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
          <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): why deletion cannot linger, and what hashing embeddings give up</summary>
          <p className="mt-2">
            The index here is not an incrementally maintained structure; it is recomputed as a pure function of the current corpus on every change. Deletion therefore needs no invalidation protocol: the next search simply never sees the removed chunks, which is exactly the invariant the Python export asserts (every entry title belongs to a current document, every offset lies inside its source). A production ANN index, by contrast, may tombstone vectors and purge lazily — deleted text can linger in segments until compaction, a real operational caveat this in-page rebuild deliberately does not reproduce. Dense mode trades semantics for transparency: signed token hashing maps each token to a pseudo-random sign in a 64-dimension space, so cosine similarity counts shared tokens (with collisions adding noise) but cannot match paraphrases with no shared tokens. That limitation is the lesson: hybrid RRF keeps the lexical ranker authoritative where words match exactly, and lets dense ranking only break ties by rank fusion — scores from different scales are never averaged raw.
          </p>
        </details>
        <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the ingestion subsection: KaTeX BM25/cosine/RRF formulas, deletion-outcome prediction, step strip, expandable rebuild-invariant derivation, query-term highlighting, Python snapshot export) · live computation uses only the current browser page. Next: <Link href="/labs/retrieval" className="underline underline-offset-2 hover:text-foreground">lexical reranking and cited answers on the fixed corpus</Link> (follow-up audit).</p>
        <p className="mt-4 text-sm">
          <Link href="/labs/retrieval" className="underline underline-offset-4 hover:text-foreground">← Back to the fixed-corpus retrieval lab</Link>
        </p>
      </section>
    </div>
  );
}
