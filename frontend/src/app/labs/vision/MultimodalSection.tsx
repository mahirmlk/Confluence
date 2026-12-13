"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import {
  MULTIMODAL_FEATURES,
  evaluateTextQuery,
  makeMultimodalGallery,
  retrieveByText,
} from "@confluence/vision-core/multimodal-core";

const CLASS_LABELS = ["horizontal bar", "vertical bar", "plus"] as const;
const COSINE_TEX = "\\cos(u_{\\mathrm{text}},v_{\\mathrm{image}})=\\frac{u\\cdot v}{\\|u\\|\\,\\|v\\|}";
const PRESET_QUERIES = [
  { query: "horizontal bar", expectedLabel: 0 },
  { query: "tall vertical shape", expectedLabel: 1 },
  { query: "plus sign cross", expectedLabel: 2 },
  { query: "wide horizontal dense shape", expectedLabel: 0 },
] as const;

function GalleryThumb({ pixels, label }: { pixels: number[]; label: string }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, 16, 16);
    pixels.forEach((value, index) => {
      const shade = Math.round(255 - Math.max(0, Math.min(1, value)) * 215);
      ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
      ctx.fillRect(index % 16, Math.floor(index / 16), 1, 1);
    });
  }, [pixels]);
  return <canvas ref={ref} width={16} height={16} style={{ width: 48, height: 48, imageRendering: "pixelated" }} aria-label={label} role="img" />;
}

export function MultimodalSection() {
  const gallery = useMemo(() => makeMultimodalGallery(100), []);
  const [query, setQuery] = useState("horizontal bar");
  const [k, setK] = useState(5);
  const [error, setError] = useState("");
  const [prediction, setPrediction] = useState<number | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [activeClass, setActiveClass] = useState<number | null>(null);
  useEffect(() => { setPredictionChecked(false); }, [query, k]);
  const cosineHtml = useMemo(() => katex.renderToString(COSINE_TEX, { throwOnError: false }), []);

  const outcome = useMemo(() => {
    try {
      const retrieval = retrieveByText(gallery, query, k);
      const byId = new Map(gallery.map((item) => [item.id, item]));
      const evaluations = PRESET_QUERIES.map((preset) => evaluateTextQuery(gallery, preset.query, preset.expectedLabel, 3));
      return { retrieval, byId, evaluations, failure: "" };
    } catch (caught) {
      return { retrieval: null, byId: new Map(), evaluations: [], failure: caught instanceof Error ? caught.message : "Query failed." };
    }
  }, [gallery, query, k]);

  useEffect(() => {
    setError(outcome.failure);
  }, [outcome.failure]);

  const meanPrecision = outcome.evaluations.length
    ? outcome.evaluations.reduce((sum, e) => sum + e.precisionAtK, 0) / outcome.evaluations.length
    : null;

  const topResult = outcome.retrieval?.results[0] ?? null;
  const actualTopLabel: number | null = topResult ? (outcome.byId.get(topResult.id)?.label ?? null) : null;
  const exportPython = () => {
    if (!outcome.retrieval) return;
    const lines = [
      "# Recompute exact cosine retrieval over the authored gallery embeddings in plain Python.",
      "import math",
      `query_embedding = [${outcome.retrieval.queryEmbedding.map((value) => value.toFixed(4)).join(", ")}]`,
      `gallery = [${gallery.map((item) => `(${item.id}, ${item.label}, [${item.embedding.map((value: number) => value.toFixed(4)).join(", ")}])`).join(", ")}]`,
      "def cosine(u, v):",
      "    return sum(a * b for a, b in zip(u, v)) / (math.sqrt(sum(a * a for a in u)) * math.sqrt(sum(b * b for b in v)))",
      "ranked = sorted(((cosine(query_embedding, emb), item_id) for item_id, _, emb in gallery), reverse=True)",
      `top_ids = [item_id for _, item_id in ranked[:${k}]]`,
      `lesson_ids = [${outcome.retrieval.results.map((row) => row.id).join(", ")}]`,
      "print(f\"top-k ids recomputed={top_ids} lesson computed: {lesson_ids} match={top_ids == lesson_ids}\")",
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "multimodal-retrieval-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  return (
    <section className="card" aria-labelledby="multimodal-title" style={{ marginTop: "1rem" }}>
      <h2 id="multimodal-title">Multimodal retrieval · text ↔ image over authored feature alignment</h2>
      <p>
        A 30-image seeded gallery (10 per shape class) searched by text. Images embed through deterministic pixel statistics
        ({MULTIMODAL_FEATURES.join(", ")}); text embeds through keyword rules onto the <strong>same</strong> dimensions; retrieval is exact cosine search.
        This is a transparent teaching alignment — explicitly <strong>not</strong> a trained dual encoder: no contrastive learning, no CLIP, no pretrained weights.
        Queries the rules cannot describe (try “striped sphere”) will retrieve by partial feature overlap only, and the metrics below say so by construction.
      </p>
      <p className="mt-2 text-sm text-muted-foreground">Both embedders write into the same six named dimensions, so ranking is exact cosine search: <span role="math" aria-label="cross-modal cosine similarity" dangerouslySetInnerHTML={{ __html: cosineHtml }} />.</p>

      <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-labelledby="multimodal-predict-title">
        <h3 id="multimodal-predict-title" className="text-sm font-semibold">Predict before you search</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the current text query, predict the class label of the top-1 retrieved image. The check grades against the measured nearest neighbor by cosine. Changing the query or k resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Top-1 class prediction">
          {CLASS_LABELS.map((label, index) => (
            <button key={label} type="button" aria-pressed={prediction === index} onClick={() => { setPrediction(index); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === index ? "bg-secondary" : ""}`}>{label}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={prediction === null || actualTopLabel === null} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && outcome.retrieval && actualTopLabel !== null && topResult && (
          <p role="status" className="mt-2 text-sm">{prediction === actualTopLabel
            ? `Correct: the top-1 neighbor is a ${CLASS_LABELS[actualTopLabel]} image (cos ${topResult.score.toFixed(3)}).`
            : `Not this time: the top-1 neighbor is a ${CLASS_LABELS[actualTopLabel]} image (cos ${topResult.score.toFixed(3)}). Read the query vector above — only the features your words set can pull their matching class up.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Embed the text</strong> — keyword rules write onto the six shared feature dimensions.</li>
          <li><strong className="text-foreground">2. Embed the images</strong> — the same six statistics computed from pixels.</li>
          <li><strong className="text-foreground">3. Cosine-rank top-k</strong> — exact search; preset precision@3 says how honest the alignment is.</li>
        </ol>
      </div>

      <div className="mt-4 flex flex-wrap items-end gap-4">
        <label className="min-w-64 flex-1 text-sm">
          <span className="text-muted-foreground">Text query</span>
          <input aria-label="Multimodal text query" type="text" value={query} maxLength={120} onChange={(event) => setQuery(event.target.value)} className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring" />
        </label>
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Top-k</span><output className="font-mono">{k}</output></span>
          <input aria-label="Multimodal top-k" type="range" min={1} max={10} step={1} value={k} onChange={(event) => setK(Number(event.target.value))} className="mt-2 w-36 accent-blue-600" />
        </label>
      </div>
      <div className="mt-2 flex flex-wrap gap-2" aria-label="Preset queries">
        {PRESET_QUERIES.map((preset) => (
          <button
            key={preset.query}
            type="button"
            onClick={() => setQuery(preset.query)}
            aria-pressed={query === preset.query}
            className={`rounded-full border px-3 py-1 text-xs ${query === preset.query ? "border-foreground bg-foreground text-background" : "border-border bg-background hover:border-foreground/40"}`}
          >
            {preset.query}
          </button>
        ))}
      </div>
      {error && <p className="mt-2 text-sm text-destructive" role="alert">{error}</p>}

      {outcome.retrieval && (
        <>
          <p className="mt-2 font-mono text-xs tabular-nums text-muted-foreground" role="status">
            query vector: [{outcome.retrieval.queryEmbedding.map((v) => v.toFixed(2)).join(", ")}]
          </p>
          <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-muted-foreground" role="group" aria-label="Result class highlighting and export">
            <span className="font-medium">Highlight class:</span>
            {CLASS_LABELS.map((label, index) => (
              <button key={label} type="button" aria-pressed={activeClass === index} onClick={() => setActiveClass((current) => (current === index ? null : index))} className={`rounded-full border border-border px-2.5 py-1 font-medium hover:bg-secondary ${activeClass === index ? "bg-secondary text-foreground" : ""}`}>{label}</button>
            ))}
            <button type="button" onClick={exportPython} className="rounded-full border border-border px-2.5 py-1 font-medium hover:bg-secondary">Export Python</button>
          </div>
          <ol className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-5" aria-label={`Top ${k} images for query ${query}`}>
            {outcome.retrieval.results.map((row, rank) => {
              const item = outcome.byId.get(row.id);
              if (!item) return null;
              return (
                <li key={row.id} style={activeClass !== null && item.label !== activeClass ? { opacity: 0.15 } : undefined} className="rounded-xl border border-border bg-background p-3 text-center">
                  <GalleryThumb pixels={item.pixels} label={`Gallery image ${item.id}, ${CLASS_LABELS[item.label]}`} />
                  <p className="mt-1 font-mono text-xs tabular-nums">#{rank + 1} · cos {row.score.toFixed(3)}</p>
                  <p className="text-xs text-muted-foreground">{CLASS_LABELS[item.label]}</p>
                </li>
              );
            })}
          </ol>
        </>
      )}

      <div className="mt-4 overflow-x-auto rounded-lg border border-border">
        <table className="w-full min-w-[520px] text-left text-sm">
          <caption className="sr-only">Preset query evaluation at k=3 against the gallery labels</caption>
          <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground">
            <tr><th className="px-3 py-2">Preset query</th><th className="px-3 py-2">Expected</th><th className="px-3 py-2">Precision@3</th><th className="px-3 py-2">Recall@3 (of 10)</th></tr>
          </thead>
          <tbody className="divide-y divide-border">
            {outcome.evaluations.map((evaluation) => (
              <tr key={evaluation.query}>
                <th scope="row" className="px-3 py-2 font-medium">“{evaluation.query}”</th>
                <td className="px-3 py-2">{CLASS_LABELS[evaluation.expectedLabel]}</td>
                <td className="px-3 py-2 font-mono tabular-nums">{evaluation.precisionAtK.toFixed(3)}</td>
                <td className="px-3 py-2 font-mono tabular-nums">{evaluation.recallAtK.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-muted-foreground" role="status">
        Mean preset precision@3: {meanPrecision === null ? "unavailable" : meanPrecision.toFixed(3)}.
        A trained dual encoder learns this alignment from paired data; here it is authored — every success and failure above is traceable to the six named features, which is the lesson.
      </p>
      <details className="mt-3 rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
        <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): why a shared authored space works at all — and where it breaks</summary>
        <p className="mt-2">
          Cosine similarity is only meaningful across modalities because both embedders write onto the same named dimensions: image statistics like horizontal-vs-vertical energy and density occupy the same coordinates that text keywords like “horizontal”, “tall”, and “plus” set. A query vector is therefore not magic — it is a hand-built point in image-feature space, and nearest neighbors are the images whose statistics point the same way. Precision@k counts how many of the top-k share the preset&apos;s expected label; recall@3 divides by the 10 gallery images of that class. The failure mode is built in: a query whose words set no (or wrong) features — “striped sphere” — produces a near-empty or misleading vector, and cosine then ranks by whatever partial overlap remains. A trained dual encoder replaces both hand-written embedders with learned ones fitted so paired text/image points align; the interface (embed → cosine → rank) is identical, which is why this fixture can teach the mechanics honestly while disclaiming the learned alignment.
        </p>
      </details>
      <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the multimodal subsection: KaTeX cross-modal cosine formula, top-1-class prediction, step strip, expandable shared-space derivation, class highlighting, Python retrieval recompute) · live computation uses only the current browser page. Next in the lab sequence: the diffusion lab (<a className="underline underline-offset-2" href="/labs/generative">/labs/generative</a>). <strong className="text-foreground">Vision page complete with this subsection (main + CNN + detection + segmentation + ViT + multimodal).</strong></p>
    </section>
  );
}
