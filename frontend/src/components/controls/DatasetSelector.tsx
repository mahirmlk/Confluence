"use client";

import React, { useState, useEffect, useMemo } from "react";
import { useAppStore, FAMILY_DATASETS } from "@confluence/ui-core/store";
import type { DatasetMetaV2 } from "@confluence/api-core/client";
import { readDatasetCatalogCache } from "@/lib/datasets/catalog-cache";
import { localBuiltin2dDatasetCapability, localBuiltinClassificationCapability } from "@confluence/compute-core/local-dataset-capabilities";
import catalogSeed from "@confluence/datasets-core/catalog-seed";

const BUNDLED_CATALOG: DatasetMetaV2[] = Array.isArray((catalogSeed as { datasets?: unknown }).datasets)
  ? (catalogSeed as { datasets: DatasetMetaV2[] }).datasets
  : [];

type DatasetSource = "synthetic" | "real-world";

interface DatasetSelectorProps {
  onDatasetInfo?: (dataset: DatasetMetaV2 | null) => void;
}

const SYNTHETIC_DESCRIPTIONS: Record<string, string> = {
  moons: "Two interlocking crescents. A straight decision boundary struggles here, which makes this dataset ideal for showing nonlinear boundaries.",
  circles: "One class forms a ring around another — no straight line can separate a ring from its center.",
  blobs: "Gaussian clusters of points. Well-separated blobs are easy; increasing noise makes the clusters overlap.",
  "blobs-3class": "Three Gaussian clusters, one per class.",
  "blobs-4class": "Four Gaussian clusters, one per class.",
  spirals: "Two intertwined spirals winding around a shared center.",
  xor: "Four clusters in an XOR arrangement: diagonal pairs share a class, so neither axis alone separates them.",
  "linearly-separable": "Two groups that a straight line can separate cleanly — a good sanity check for any classifier.",
  checkerboard: "A grid of alternating class squares. Local methods follow the squares; global linear models cannot.",
  sine: "A sine wave with controlled noise — increasing noise shows how much target variation no model can predict from position alone.",
};

function mulberry32(seed: number) {
  let state = seed;
  return () => {
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface PreviewPoint { x: number; y: number; c: number }

/** Deterministic representative sample of a synthetic generator's shape.
    This is a data preview only — no model is fitted to it. */
function syntheticPreviewPoints(name: string): PreviewPoint[] | null {
  const rnd = mulberry32(42);
  const jitter = (amount: number) => (rnd() + rnd() - 1) * amount;
  const cluster = (cx: number, cy: number, c: number, count: number, spread: number): PreviewPoint[] =>
    Array.from({ length: count }, () => ({ x: cx + jitter(spread), y: cy + jitter(spread), c }));
  switch (name) {
    case "moons":
      return Array.from({ length: 36 }, (_, i) => {
        const t = (i / 35) * Math.PI;
        return [
          { x: Math.cos(t) + jitter(0.05), y: Math.sin(t) + jitter(0.05), c: 0 },
          { x: 1 - Math.cos(t) + jitter(0.05), y: 0.55 - Math.sin(t) * 0.85 + jitter(0.05), c: 1 },
        ];
      }).flat();
    case "circles":
      return [
        ...Array.from({ length: 36 }, (_, i) => {
          const t = (i / 36) * Math.PI * 2;
          return { x: Math.cos(t) + jitter(0.04), y: Math.sin(t) + jitter(0.04), c: 0 };
        }),
        ...Array.from({ length: 18 }, (_, i) => {
          const t = (i / 18) * Math.PI * 2;
          return { x: Math.cos(t) * 0.45 + jitter(0.04), y: Math.sin(t) * 0.45 + jitter(0.04), c: 1 };
        }),
      ];
    case "blobs":
      return [...cluster(-1.3, 0.9, 0, 18, 0.4), ...cluster(1.2, 0.8, 1, 18, 0.4)];
    case "blobs-3class":
      return [...cluster(-1.3, 1, 0, 14, 0.35), ...cluster(1.3, 1, 1, 14, 0.35), ...cluster(0, -1.2, 2, 14, 0.35)];
    case "blobs-4class":
      return [...cluster(-1.2, 1, 0, 11, 0.3), ...cluster(1.2, 1, 1, 11, 0.3), ...cluster(-1.2, -1, 2, 11, 0.3), ...cluster(1.2, -1, 3, 11, 0.3)];
    case "xor":
      return [...cluster(-1, 1, 1, 10, 0.3), ...cluster(1, 1, 0, 10, 0.3), ...cluster(-1, -1, 0, 10, 0.3), ...cluster(1, -1, 1, 10, 0.3)];
    case "spirals":
      return Array.from({ length: 2 }, (_, arm) =>
        Array.from({ length: 34 }, (_, i) => {
          const t = (i / 33) * Math.PI * 3 + arm * Math.PI;
          return { x: Math.cos(t) * (0.3 + i * 0.03) + jitter(0.03), y: Math.sin(t) * (0.3 + i * 0.03) + jitter(0.03), c: arm };
        })).flat();
    case "linearly-separable":
      return [
        ...Array.from({ length: 20 }, (_, i) => ({ x: -1.5 + i * 0.16 + jitter(0.08), y: -1.5 + i * 0.16 + 0.8 + jitter(0.08), c: 0 })),
        ...Array.from({ length: 20 }, (_, i) => ({ x: -1.5 + i * 0.16 + jitter(0.08), y: -1.5 + i * 0.16 - 0.8 + jitter(0.08), c: 1 })),
      ];
    case "checkerboard":
      return Array.from({ length: 16 }, (_, i) => {
        const gx = i % 4;
        const gy = Math.floor(i / 4);
        return { x: -1.5 + gx + jitter(0.22), y: -1.5 + gy + jitter(0.22), c: (gx + gy) % 2 };
      });
    case "sine":
      return Array.from({ length: 40 }, (_, i) => {
        const x = -3 + (i / 39) * 6;
        return { x, y: Math.sin(x) + jitter(0.12), c: 0 };
      });
    default:
      return null;
  }
}

function SyntheticDatasetPreview({ name }: { name: string }) {
  const points = useMemo(() => syntheticPreviewPoints(name), [name]);
  if (!points || points.length === 0) return null;
  const minX = Math.min(...points.map((p) => p.x));
  const maxX = Math.max(...points.map((p) => p.x));
  const minY = Math.min(...points.map((p) => p.y));
  const maxY = Math.max(...points.map((p) => p.y));
  const rangeX = maxX - minX || 1;
  const rangeY = maxY - minY || 1;
  return (
    <div>
      <svg viewBox="0 0 160 100" className="h-24 w-full rounded-lg border border-border bg-card" role="img" aria-label={`Representative sample of the ${name} dataset distribution`}>
        {points.map((point, index) => (
          <circle
            key={index}
            cx={8 + ((point.x - minX) / rangeX) * 144}
            cy={92 - ((point.y - minY) / rangeY) * 84}
            r={2.4}
            fill={`var(--lab-class-${point.c})`}
          />
        ))}
      </svg>
      <p className="mt-1.5 text-xs text-muted-foreground">Representative sample of the dataset distribution.</p>
    </div>
  );
}

const CATEGORY_LABELS: Record<string, string> = {
  general: "General",
  healthcare: "Healthcare",
  finance: "Finance",
  housing: "Housing",
  business: "Business",
};

export function DatasetSelector({ onDatasetInfo }: DatasetSelectorProps) {
  const { family, datasetName, setDatasetName, nSamples, noise } = useAppStore();
  const [datasetSearch, setDatasetSearch] = useState("");
  const [source, setSource] = useState<DatasetSource>("synthetic");
  const [realDatasets, setRealDatasets] = useState<DatasetMetaV2[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [usingCachedCatalog, setUsingCachedCatalog] = useState(false);
  const [selectedCategory, setSelectedCategory] = useState<string | null>(null);

  const syntheticDatasets = FAMILY_DATASETS[family];
  const datasetQuery = datasetSearch.trim().toLowerCase();
  const visibleSyntheticDatasets = syntheticDatasets.filter((d) =>
    !datasetQuery || d.toLowerCase().includes(datasetQuery) || (SYNTHETIC_DESCRIPTIONS[d] ?? "").toLowerCase().includes(datasetQuery));
  const syntheticOptions = visibleSyntheticDatasets.includes(datasetName)
    ? visibleSyntheticDatasets
    : [datasetName, ...visibleSyntheticDatasets].filter((d) => syntheticDatasets.includes(d));
  const builtinCapability = localBuiltin2dDatasetCapability(datasetName);
  const registeredCapability = family === "classification" ? localBuiltinClassificationCapability(datasetName) : null;
  const selectedDatasetDescription = SYNTHETIC_DESCRIPTIONS[datasetName]
    ?? (registeredCapability
      ? `${registeredCapability.rows} bundled rows · ${registeredCapability.featureNames.join(" and ")} · ${registeredCapability.classCount} target classes, used as-is in this browser.`
      : builtinCapability?.generatorParameter ?? "Bundled dataset used as-is in this browser.");
  const selectedDatasetMeta = registeredCapability
    ? `${registeredCapability.rows} samples · ${registeredCapability.featureNames.length} features · ${registeredCapability.classCount} classes`
    : builtinCapability
      ? `${nSamples} samples · ${builtinCapability.inputFeatures} features · ${builtinCapability.classCount} classes · noise ${noise.toFixed(2)}`
      : `${nSamples} samples`;

  useEffect(() => {
    if (source === "real-world") {
      let active = true;
      setLoading(true);
      setError(null);
      readDatasetCatalogCache()
        .then((cached) => {
          if (!active) return;
          if (cached) {
            setRealDatasets(cached.datasets.filter((d) => d.source !== "synthetic" && d.family === family));
            setUsingCachedCatalog(true);
          } else {
            setRealDatasets(BUNDLED_CATALOG.filter((d) => d.source !== "synthetic" && d.family === family));
            setUsingCachedCatalog(false);
          }
          setError(null);
        })
        .catch(() => {
          if (active) {
            setRealDatasets(BUNDLED_CATALOG.filter((d) => d.source !== "synthetic" && d.family === family));
            setUsingCachedCatalog(false);
            setError(null);
          }
        })
        .finally(() => { if (active) setLoading(false); });
      return () => { active = false; };
    }
  }, [source, family]);

  const categories = useMemo(() => {
    const cats: Record<string, DatasetMetaV2[]> = {};
    for (const ds of realDatasets) {
      if (!cats[ds.category]) cats[ds.category] = [];
      cats[ds.category].push(ds);
    }
    return cats;
  }, [realDatasets]);

  const filteredRealDatasets = useMemo(() => {
    if (!selectedCategory) return realDatasets;
    return realDatasets.filter((d) => d.category === selectedCategory);
  }, [realDatasets, selectedCategory]);

  const handleSelect = (name: string) => {
    setDatasetName(name);
    if (source === "real-world") {
      const ds = realDatasets.find((d) => d.name === name);
      onDatasetInfo?.(ds ?? null);
    } else {
      onDatasetInfo?.(null);
    }
  };

  return (
    <div className="space-y-3">
      {/* Source Toggle */}
      <div className="flex rounded-md border border-border overflow-hidden">
        {(["synthetic", "real-world"] as DatasetSource[]).map((s) => (
          <button
            key={s}
            onClick={() => {
              setSource(s);
              setSelectedCategory(null);
              if (s === "synthetic") {
                setDatasetName(FAMILY_DATASETS[family][0]);
              }
            }}
            className={`flex-1 min-h-11 px-3 py-2 text-sm font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring ${
              source === s ? "bg-accent text-accent-foreground" : "text-muted-foreground hover:bg-accent hover:text-foreground"
            }`}
          >
            {s === "synthetic" ? "Synthetic" : "Real World"}
          </button>
        ))}
      </div>

      {/* Synthetic Datasets */}
      {source === "synthetic" && (
        <div className="space-y-3">
          <div className="space-y-2">
            <label htmlFor="dataset-search" className="text-sm font-medium text-foreground">Search datasets</label>
            <input
              id="dataset-search"
              type="search"
              value={datasetSearch}
              onChange={(e) => setDatasetSearch(e.target.value)}
              placeholder="Search by name or description…"
              className="min-h-11 w-full rounded-lg border border-border bg-background px-3 text-sm text-foreground placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            />
          </div>
          <div className="space-y-2">
            <label htmlFor="dataset-select" className="text-sm font-medium text-foreground">Dataset</label>
            <select
              id="dataset-select"
              value={datasetName}
              onChange={(e) => handleSelect(e.target.value)}
              className="min-h-11 w-full rounded-lg border border-border bg-background px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              {syntheticOptions.map((d) => (
                <option key={d} value={d}>{d}</option>
              ))}
            </select>
          </div>
          <div className="space-y-2 rounded-xl bg-surface-2 p-4">
            <SyntheticDatasetPreview name={datasetName} />
            <p className="text-sm font-medium capitalize text-foreground">{datasetName.replaceAll("-", " ")}</p>
            <p className="text-sm leading-relaxed text-muted-foreground">{selectedDatasetDescription}</p>
            <p className="text-[13px] tabular-nums text-muted-foreground">{selectedDatasetMeta}</p>
          </div>
        </div>
      )}

      {/* Real World Datasets */}
      {source === "real-world" && (
        <div className="space-y-2">
          {/* Category Filter */}
          <div className="flex flex-wrap gap-1">
            <button
              onClick={() => setSelectedCategory(null)}
              className={`px-2 py-0.5 rounded text-[10px] font-medium transition-colors ${
                !selectedCategory ? "bg-primary text-primary-foreground" : "bg-muted text-muted-foreground hover:bg-accent"
              }`}
            >
              All
            </button>
            {Object.keys(categories).map((cat) => (
              <button
                key={cat}
                onClick={() => setSelectedCategory(cat)}
                className={`px-2 py-0.5 rounded text-[10px] font-medium transition-colors ${
                  selectedCategory === cat ? "bg-primary text-primary-foreground" : "bg-muted text-muted-foreground hover:bg-accent"
                }`}
              >
                {CATEGORY_LABELS[cat] || cat}
              </button>
            ))}
          </div>

          {/* Dataset List */}
          {loading ? (
            <div className="text-xs text-muted-foreground animate-pulse">Loading datasets...</div>
          ) : error ? (
            <div className="text-xs text-red-500 bg-red-50 dark:bg-red-950 rounded-md p-2">{error}</div>
          ) : (
            <>
            {usingCachedCatalog && <p role="status" className="text-[10px] text-muted-foreground">Showing saved catalog metadata. Previously opened sample previews may be available offline; otherwise a connection is needed.</p>}
            <div className="space-y-1 max-h-48 overflow-y-auto">
              {filteredRealDatasets.map((ds) => (
                <button
                  key={ds.name}
                  onClick={() => handleSelect(ds.name)}
                  className={`w-full text-left rounded-md border p-2 transition-colors ${
                    datasetName === ds.name
                      ? "border-primary bg-primary/5"
                      : "border-border hover:border-primary/50"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium text-foreground">{ds.display_name}</span>
                    <div className="flex gap-1">
                      {ds.n_classes && (
                        <span className="text-[9px] px-1 rounded bg-blue-100 text-blue-700 dark:bg-blue-900 dark:text-blue-300">
                          {ds.n_classes}cls
                        </span>
                      )}
                      <span className="text-[9px] px-1 rounded bg-muted text-muted-foreground">
                        {ds.n_features}d
                      </span>
                    </div>
                  </div>
                  <p className="text-[10px] text-muted-foreground mt-0.5 line-clamp-1">{ds.description}</p>
                </button>
              ))}
            </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
