"use client";

import { useMemo, useState } from "react";
import {
  AUTHORED_VOCABULARY,
  EMBEDDING_FEATURES,
  EMBEDDING_MODEL_CARD,
  nearestNeighbors,
  projectVocabulary2d,
} from "@/lib/embeddings/authored-embeddings.mjs";

const METRICS = [
  { value: "cosine", label: "cosine similarity" },
  { value: "dot", label: "dot product" },
  { value: "euclidean", label: "euclidean distance" },
] as const;

export function EmbeddingExplorerSection() {
  const [word, setWord] = useState("dog");
  const [metric, setMetric] = useState<(typeof METRICS)[number]["value"]>("cosine");
  const [k, setK] = useState(5);

  const result = useMemo(() => nearestNeighbors(word, metric, k), [word, metric, k]);
  const projection = useMemo(() => projectVocabulary2d(), []);
  const words = AUTHORED_VOCABULARY.map((entry) => entry.word);
  const selectedVector = AUTHORED_VOCABULARY.find((entry) => entry.word === word)?.vector ?? [];

  const xs = projection.projections.map((p) => p.x);
  const ys = projection.projections.map((p) => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const width = 560;
  const height = 300;
  const px = (x: number) => 30 + ((x - minX) / Math.max(1e-9, maxX - minX)) * (width - 60);
  const py = (y: number) => height - 30 - ((y - minY) / Math.max(1e-9, maxY - minY)) * (height - 60);
  const neighborWords = new Set(result.neighbors.map((n) => n.word));
  const scoreMax = Math.max(...result.neighbors.map((n) => Math.abs(n.score)), 1e-12);
  const totalExplained = projection.explainedVarianceRatio[0] + projection.explainedVarianceRatio[1];

  return (
    <section className="mt-8 border-t border-border pt-6" aria-labelledby="embedding-explorer-title">
      <h2 id="embedding-explorer-title" className="text-lg font-semibold">Embedding explorer · exact nearest neighbors over teaching vectors</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Model card: <span className="font-mono">{EMBEDDING_MODEL_CARD.name}</span> — {EMBEDDING_MODEL_CARD.kind}: {EMBEDDING_MODEL_CARD.vocabularySize} words × {EMBEDDING_MODEL_CARD.dimensions} interpretable features ({EMBEDDING_FEATURES.join(", ")}).
        These are <strong className="text-foreground">not pretrained embeddings</strong>: neighbors are meaningful because the authored features encode semantics transparently. Search is exact brute force; compare cosine (direction), dot (direction × norm), and euclidean (absolute distance) rankings — they disagree for a reason you can inspect below. A real sentence-embedding model behind this same interface (pinned revision/license) remains tracked LLM-01 work.
      </p>

      <div className="mt-4 flex flex-wrap items-end gap-4">
        <label className="text-sm">
          <span className="text-muted-foreground">Query word</span>
          <select aria-label="Embedding query word" value={word} disabled={false} onChange={(event) => setWord(event.target.value)} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            {words.map((candidate) => <option key={candidate} value={candidate}>{candidate}</option>)}
          </select>
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Similarity metric</span>
          <select aria-label="Embedding similarity metric" value={metric} onChange={(event) => setMetric(event.target.value as (typeof METRICS)[number]["value"])} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            {METRICS.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
          </select>
        </label>
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Neighbors k</span><output className="font-mono">{k}</output></span>
          <input aria-label="Number of neighbors" type="range" min={1} max={10} step={1} value={k} onChange={(event) => setK(Number(event.target.value))} className="mt-2 w-36 accent-blue-600" />
        </label>
      </div>

      <p className="mt-3 text-xs text-muted-foreground" role="status">
        Query vector ({word}): [{selectedVector.map((v) => v.toFixed(1)).join(", ")}] · ‖query‖ = {result.queryNorm.toFixed(3)} · metric: {metric}
      </p>

      <div className="mt-3 grid gap-2 sm:grid-cols-2">
        <ol className="space-y-1" aria-label={`Nearest neighbors of ${word} by ${metric}`}>
          {result.neighbors.map((neighbor, rank) => (
            <li key={neighbor.word} className="flex items-center gap-2 text-sm">
              <span className="w-6 font-mono text-muted-foreground">{rank + 1}.</span>
              <span className="w-20 font-medium">{neighbor.word}</span>
              <span className="h-3 flex-1 rounded bg-secondary">
                <span className={`block h-3 rounded ${metric === "euclidean" ? "bg-amber-600" : "bg-blue-600"}`} style={{ width: `${Math.max(2, (Math.abs(neighbor.score) / scoreMax) * 100)}%` }} />
              </span>
              <span className="w-24 shrink-0 font-mono text-xs">{neighbor.score.toFixed(3)} · cos {neighbor.cosine.toFixed(3)}</span>
            </li>
          ))}
        </ol>
        <div className="rounded-lg border border-border bg-background p-3 text-xs leading-5 text-muted-foreground">
          <p><strong className="text-foreground">Why rankings differ:</strong> cosine ignores magnitude; dot rewards it (‖{word}‖ = {result.queryNorm.toFixed(2)}, neighbor norms vary); euclidean penalizes absolute feature gaps. Watch “wolf” climb under dot product despite a lower cosine than “fox”.</p>
          <p className="mt-2">Exact search cost here is O(vocabulary × dimensions) — trivial at 22 words; production ANN indices trade exactness for latency (see retrieval lab).</p>
        </div>
      </div>

      <figure className="mt-5" aria-labelledby="embedding-scatter-caption">
        <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full rounded-lg border border-border bg-card" role="img" aria-labelledby="embedding-scatter-title embedding-scatter-desc">
          <title id="embedding-scatter-title">PCA projection of the authored teaching embeddings</title>
          <desc id="embedding-scatter-desc">
            Two-dimensional PCA projection of all {EMBEDDING_MODEL_CARD.vocabularySize} authored vectors. The query word {word} is marked blue; its {k} nearest neighbors by {metric} are amber; all other words are grey. The projection explains {(totalExplained * 100).toFixed(1)}% of variance and its pairwise-distance correlation with the original space is {projection.distanceCorrelation.toFixed(3)} — proximity in this plot is approximate evidence, not exact distance.
          </desc>
          {projection.projections.map((point) => {
            const isQuery = point.word === word;
            const isNeighbor = neighborWords.has(point.word);
            return (
              <g key={point.word}>
                <circle cx={px(point.x)} cy={py(point.y)} r={isQuery ? 6 : 4} fill={isQuery ? "#2563eb" : isNeighbor ? "#d97706" : "#94a3b8"} />
                <text x={px(point.x) + 8} y={py(point.y) + 3} fontSize="11" className="fill-foreground">{point.word}</text>
              </g>
            );
          })}
        </svg>
        <figcaption id="embedding-scatter-caption" className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
          <span><span className="mr-1 inline-block h-2.5 w-2.5 rounded-full bg-blue-600" />query</span>
          <span><span className="mr-1 inline-block h-2.5 w-2.5 rounded-full bg-amber-600" />top-{k} neighbors</span>
          <span>PCA-1 {(projection.explainedVarianceRatio[0] * 100).toFixed(1)}% · PCA-2 {(projection.explainedVarianceRatio[1] * 100).toFixed(1)}% of variance</span>
          <span>distance correlation with original space: {projection.distanceCorrelation.toFixed(3)} (1.000 = distortion-free)</span>
        </figcaption>
      </figure>
    </section>
  );
}
