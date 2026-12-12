"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  MULTIMODAL_FEATURES,
  evaluateTextQuery,
  makeMultimodalGallery,
  retrieveByText,
} from "@/lib/vision/multimodal-core.mjs";

const CLASS_LABELS = ["horizontal bar", "vertical bar", "plus"] as const;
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

  return (
    <section className="card" aria-labelledby="multimodal-title" style={{ marginTop: "1rem" }}>
      <h2 id="multimodal-title">Multimodal retrieval · text ↔ image over authored feature alignment</h2>
      <p>
        A 30-image seeded gallery (10 per shape class) searched by text. Images embed through deterministic pixel statistics
        ({MULTIMODAL_FEATURES.join(", ")}); text embeds through keyword rules onto the <strong>same</strong> dimensions; retrieval is exact cosine search.
        This is a transparent teaching alignment — explicitly <strong>not</strong> a trained dual encoder: no contrastive learning, no CLIP, no pretrained weights.
        Queries the rules cannot describe (try “striped sphere”) will retrieve by partial feature overlap only, and the metrics below say so by construction.
      </p>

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
          <ol className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-5" aria-label={`Top ${k} images for query ${query}`}>
            {outcome.retrieval.results.map((row, rank) => {
              const item = outcome.byId.get(row.id);
              if (!item) return null;
              return (
                <li key={row.id} className="rounded-xl border border-border bg-background p-3 text-center">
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
    </section>
  );
}
