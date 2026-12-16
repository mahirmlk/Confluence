"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import {
  AUTHORED_VOCABULARY,
  EMBEDDING_FEATURES,
  EMBEDDING_MODEL_CARD,
  nearestNeighbors,
  projectVocabulary2d,
} from "@confluence/embeddings-core/authored-embeddings";

const COS_TEX = "\\cos(u,v)=\\frac{u\\cdot v}{\\|u\\|\\,\\|v\\|}";
const DOT_TEX = "u\\cdot v=\\|u\\|\\,\\|v\\|\\cos(u,v)";
const EUCLID_TEX = "d(u,v)=\\sqrt{\\sum_i(u_i-v_i)^2}";

const METRICS = [
  { value: "cosine", label: "cosine similarity" },
  { value: "dot", label: "dot product" },
  { value: "euclidean", label: "euclidean distance" },
] as const;

export function EmbeddingExplorerSection() {
  const [word, setWord] = useState("dog");
  const [metric, setMetric] = useState<(typeof METRICS)[number]["value"]>("cosine");
  const [k, setK] = useState(5);
  const [prediction, setPrediction] = useState("");
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [activeGroup, setActiveGroup] = useState<"query" | "neighbors" | "others" | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  useEffect(() => { setPredictionChecked(false); }, [word, metric, k]);
  const equationHtml = useMemo(() => ({
    cos: katex.renderToString(COS_TEX, { throwOnError: false }),
    dot: katex.renderToString(DOT_TEX, { throwOnError: false }),
    euclid: katex.renderToString(EUCLID_TEX, { throwOnError: false }),
  }), []);
  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", "560");
    clone.setAttribute("height", "300");
    const text = new XMLSerializer().serializeToString(clone);
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "embedding-pca-scatter.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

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
  const actualTopWord = result.neighbors[0]?.word ?? null;
  const exportPython = () => {
    const lines = [
      "# Recompute exact nearest neighbors over the authored teaching vectors in plain Python.",
      "import math",
      `vectors = {${AUTHORED_VOCABULARY.map((entry) => `"${entry.word}": [${entry.vector.map((value) => value.toFixed(4)).join(", ")}]`).join(", ")}}`,
      `query = "${word}"`,
      `metric = "${metric}"`,
      "def score(u, v):",
      "    if metric == 'cosine':",
      "        return sum(a * b for a, b in zip(u, v)) / (math.sqrt(sum(a * a for a in u)) * math.sqrt(sum(b * b for b in v)))",
      "    if metric == 'dot':",
      "        return sum(a * b for a, b in zip(u, v))",
      "    return -math.sqrt(sum((a - b) ** 2 for a, b in zip(u, v)))",
      "ranked = sorted(((score(vectors[query], vec), w) for w, vec in vectors.items() if w != query), reverse=True)",
      `print("top-" + str(${k}) + ": " + ", ".join(w for _, w in ranked[:${k}]))`,
      `submission = [${result.neighbors.map((n) => `"${n.word}"`).join(", ")}]`,
      "print(f\"matches lesson ranking: {[w for _, w in ranked[:len(submission)]] == submission}\")",
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "embedding-neighbors-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  return (
    <section className="mt-8 border-t border-border pt-6" aria-labelledby="embedding-explorer-title">
      <h2 id="embedding-explorer-title" className="text-lg font-semibold">Embedding explorer · exact nearest neighbors over teaching vectors</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Model card: <span className="font-mono">{EMBEDDING_MODEL_CARD.name}</span> — {EMBEDDING_MODEL_CARD.kind}: {EMBEDDING_MODEL_CARD.vocabularySize} words × {EMBEDDING_MODEL_CARD.dimensions} interpretable features ({EMBEDDING_FEATURES.join(", ")}).
        These are <strong className="text-foreground">not pretrained embeddings</strong>: neighbors are meaningful because the authored features encode semantics transparently. Search is exact brute force; compare cosine (direction), dot (direction × norm), and euclidean (absolute distance) rankings — they disagree for a reason you can inspect below. A real pretrained sentence-embedding model (pinned revision/license) runs in the next subsection below — compare its measured cosines against these exact teaching rankings.
      </p>

      <section className="mt-4 rounded-lg border border-border bg-card p-4" aria-labelledby="embedding-predict-title">
        <h3 id="embedding-predict-title" className="text-sm font-semibold">Predict before you query</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the current query word, metric, and k, predict the top-1 nearest neighbor — then check against the exact ranking. Changing the word, metric, or k resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Top neighbor prediction">
          <label className="text-sm text-muted-foreground" htmlFor="embedding-prediction">Top neighbor will be
            <select id="embedding-prediction" value={prediction} onChange={(event) => { setPrediction(event.target.value); setPredictionChecked(false); }} className="ml-2 rounded-md border border-border bg-background px-2 py-1.5 text-foreground">
              <option value="">Choose a word</option>
              {words.filter((candidate) => candidate !== word).map((candidate) => <option key={candidate} value={candidate}>{candidate}</option>)}
            </select>
          </label>
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !actualTopWord} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && actualTopWord && (
          <p role="status" className="mt-2 text-sm">{prediction === actualTopWord
            ? `Correct: the top neighbor by ${metric} is ${actualTopWord} (score ${result.neighbors[0].score.toFixed(3)}).`
            : `Not this time: the top neighbor by ${metric} is ${actualTopWord}. Compare it with your pick in the “why rankings differ” panel — magnitude reorders dot product, absolute gaps reorder euclidean.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Pick query and metric</strong> — direction, direction×norm, or absolute distance.</li>
          <li><strong className="text-foreground">2. Read the exact ranking</strong> — brute-force scores over all authored vectors.</li>
          <li><strong className="text-foreground">3. Locate in the scatter</strong> — the 2D PCA view is approximate; distances there can mislead.</li>
        </ol>
      </section>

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
          <p><span role="math" aria-label="cosine similarity" dangerouslySetInnerHTML={{ __html: equationHtml.cos }} /> · <span role="math" aria-label="dot product identity" dangerouslySetInnerHTML={{ __html: equationHtml.dot }} /> · <span role="math" aria-label="euclidean distance" dangerouslySetInnerHTML={{ __html: equationHtml.euclid }} /></p>
          <p className="mt-2"><strong className="text-foreground">Why rankings differ:</strong> cosine ignores magnitude; dot rewards it (‖{word}‖ = {result.queryNorm.toFixed(2)}, neighbor norms vary); euclidean penalizes absolute feature gaps. Watch “wolf” climb under dot product despite a lower cosine than “fox”.</p>
          <p className="mt-2">Exact search cost here is O(vocabulary × dimensions) — trivial at 22 words; production ANN indices trade exactness for latency (see retrieval lab).</p>
          <details className="mt-3 rounded-md border border-border p-3">
            <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): one identity behind all three rankings, and what PCA throws away</summary>
            <p className="mt-2">
              The dot product factors exactly as ‖u‖‖v‖cos(u,v): direction agreement times both magnitudes. Cosine divides those magnitudes back out; euclidean distance obeys ‖u−v‖² = ‖u‖²+‖v‖²−2u·v (expand the square — the law of cosines in vector form), so euclidean ranking blends direction with a penalty on norm mismatch against the query. That is why a large-norm word like “wolf” can win on dot product while losing on cosine, and why switching metrics legitimately reorders neighbors rather than one being “wrong”. The scatter then projects these vectors onto the top two principal components: explained-variance ratios say how much total variance those two axes retain, and the distance correlation ({projection.distanceCorrelation.toFixed(3)}) measures how faithfully pairwise distances survive the projection. Below 1.000 the plot distorts — two words can look adjacent in 2D while being farther apart in the full space — so proximity here is a hint to verify against the exact ranking, never a substitute for it.
            </p>
          </details>
        </div>
      </div>

      <figure className="mt-5" aria-labelledby="embedding-scatter-caption">
        <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} className="h-auto w-full rounded-lg border border-border bg-card" role="img" aria-labelledby="embedding-scatter-title embedding-scatter-desc">
          <title id="embedding-scatter-title">PCA projection of the authored teaching embeddings</title>
          <desc id="embedding-scatter-desc">
            Two-dimensional PCA projection of all {EMBEDDING_MODEL_CARD.vocabularySize} authored vectors. The query word {word} is marked blue; its {k} nearest neighbors by {metric} are amber; all other words are grey. The projection explains {(totalExplained * 100).toFixed(1)}% of variance and its pairwise-distance correlation with the original space is {projection.distanceCorrelation.toFixed(3)} — proximity in this plot is approximate evidence, not exact distance.
          </desc>
          {projection.projections.map((point) => {
            const isQuery = point.word === word;
            const isNeighbor = neighborWords.has(point.word);
            const group = isQuery ? "query" : isNeighbor ? "neighbors" : "others";
            return (
              <g key={point.word} opacity={activeGroup === null || activeGroup === group ? 1 : 0.15}>
                <circle cx={px(point.x)} cy={py(point.y)} r={isQuery ? 6 : 4} fill={isQuery ? "#2563eb" : isNeighbor ? "#d97706" : "#94a3b8"} />
                <text x={px(point.x) + 8} y={py(point.y) + 3} fontSize="11" className="fill-foreground">{point.word}</text>
              </g>
            );
          })}
        </svg>
        <figcaption id="embedding-scatter-caption" className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
          <button type="button" aria-pressed={activeGroup === "query"} onClick={() => setActiveGroup((current) => (current === "query" ? null : "query"))} className={`inline-flex items-center rounded px-1 ${activeGroup === "query" ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-2.5 w-2.5 rounded-full bg-blue-600" />query</button>
          <button type="button" aria-pressed={activeGroup === "neighbors"} onClick={() => setActiveGroup((current) => (current === "neighbors" ? null : "neighbors"))} className={`inline-flex items-center rounded px-1 ${activeGroup === "neighbors" ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-2.5 w-2.5 rounded-full bg-amber-600" />top-{k} neighbors</button>
          <button type="button" aria-pressed={activeGroup === "others"} onClick={() => setActiveGroup((current) => (current === "others" ? null : "others"))} className={`inline-flex items-center rounded px-1 ${activeGroup === "others" ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-2.5 w-2.5 rounded-full bg-slate-400" />others</button>
          <span>PCA-1 {(projection.explainedVarianceRatio[0] * 100).toFixed(1)}% · PCA-2 {(projection.explainedVarianceRatio[1] * 100).toFixed(1)}% of variance</span>
          <span>distance correlation with original space: {projection.distanceCorrelation.toFixed(3)} (1.000 = distortion-free)</span>
          <button type="button" onClick={exportFigureSvg} className="rounded border border-border px-2 py-1 hover:bg-secondary">Export figure SVG</button>
          <button type="button" onClick={exportPython} className="rounded border border-border px-2 py-1 hover:bg-secondary">Export Python</button>
        </figcaption>
      </figure>

      <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the embedding subsection: KaTeX similarity formulas, top-neighbor prediction, step strip, expandable metric-identity/PCA derivation, scatter group highlighting, SVG + Python exports) · live computation uses only the current browser page. Next in this lab: <a className="underline underline-offset-2" href="#sft-dpo-title">SFT/DPO post-training below</a> (follow-up audit).</p>
    </section>
  );
}
