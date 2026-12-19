"use client";

import React, { useEffect } from "react";
import { useAppStore, ALGORITHMS } from "@confluence/ui-core/store";
import { readBrowserThemePreference, writeBrowserThemePreference } from "@confluence/preferences-core/theme-preference";

/** ML-lab destinations addressable as `/app?view=…` (ML_LAB_DESIGN §3/§6).
 * `view` is a reserved key: it is validated here and never treated as a
 * hyperparameter, so old shared URLs keep working unchanged. */
export const LAB_VIEWS = ["experiment", "compare", "notebook"] as const;
export type LabView = (typeof LAB_VIEWS)[number];

export function parseLabView(search: string): LabView | null {
  const raw = new URLSearchParams(search.startsWith("?") ? search.slice(1) : search).get("view");
  return raw !== null && (LAB_VIEWS as readonly string[]).includes(raw) ? (raw as LabView) : null;
}

const RESERVED_PARAMS = ["algo", "dataset", "family", "resolution", "noise", "nSamples", "view"] as const;

export function useUrlState() {
  const { setFamily, setAlgorithm, setHyperparameters, setDatasetName, setResolution, setNoise, setNSamples } = useAppStore();

  useEffect(() => {
    if (typeof window === "undefined") return;
    const params = new URLSearchParams(window.location.search);
    const algo = params.get("algo");
    const dataset = params.get("dataset");
    const family = params.get("family");
    const res = params.get("resolution");
    const noiseParam = params.get("noise");
    const nSamplesParam = params.get("nSamples");

    if (algo) {
      const config = ALGORITHMS.find((a) => a.name === algo);
      if (config) {
        setFamily(config.family);
        setAlgorithm(algo);
      }
    }
    if (family) setFamily(family as "classification" | "regression" | "clustering" | "dim-reduction");
    if (dataset) setDatasetName(dataset);
    if (res) setResolution(parseInt(res));
    if (noiseParam) setNoise(parseFloat(noiseParam));
    if (nSamplesParam) setNSamples(parseInt(nSamplesParam));

    const hyperParams: Record<string, number> = {};
    params.forEach((value, key) => {
      if ((RESERVED_PARAMS as readonly string[]).includes(key)) return;
      const num = parseFloat(value);
      if (!isNaN(num)) hyperParams[key] = num;
    });
    if (Object.keys(hyperParams).length > 0) setHyperparameters(hyperParams);
  }, [setFamily, setAlgorithm, setHyperparameters, setDatasetName, setResolution, setNoise, setNSamples]);
}

export function ShareButton() {
  const { algorithm, hyperparameters, datasetName, resolution, noise, nSamples } = useAppStore();

  const share = () => {
    // Share copies only the reproducible, safe configuration — never raw
    // data, notes or private IDs (ML_LAB_DESIGN §6). A current destination
    // is preserved so a Compare link reopens Compare.
    const params = new URLSearchParams();
    params.set("algo", algorithm);
    params.set("dataset", datasetName);
    params.set("resolution", String(resolution));
    params.set("noise", String(noise));
    params.set("nSamples", String(nSamples));
    Object.entries(hyperparameters).forEach(([k, v]) => params.set(k, String(v)));
    const currentView = parseLabView(window.location.search);
    if (currentView && currentView !== "experiment") params.set("view", currentView);

    const url = `${window.location.origin}/app?${params.toString()}`;
    navigator.clipboard.writeText(url).then(() => {
      alert("URL copied to clipboard!");
    });
  };

  return (
    <button onClick={share} className="px-3 py-1.5 rounded-md text-xs font-medium border border-border text-foreground hover:bg-accent transition-colors">
      Share URL
    </button>
  );
}

interface ExportButtonProps {
  canvasRef?: React.RefObject<HTMLCanvasElement | null>;
  metrics?: Record<string, unknown>;
  config?: Record<string, unknown>;
}

export function ExportButton({ canvasRef, metrics, config }: ExportButtonProps) {
  const exportPNG = () => {
    const canvas = canvasRef?.current;
    if (!canvas) return;
    // Composite title + provenance into the file (§6): exported evidence
    // must carry its configuration instead of circulating as a bare image.
    const titleHeight = 40;
    const footerHeight = 64;
    const out = document.createElement("canvas");
    out.width = Math.max(canvas.width, 640);
    out.height = canvas.height + titleHeight + footerHeight;
    const ctx = out.getContext("2d");
    if (!ctx) return;
    const darkExport = document.documentElement.classList.contains("dark");
    ctx.fillStyle = darkExport ? "#242625" : "#FFFEFB";
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.fillStyle = darkExport ? "#FFF9EF" : "#272C2B";
    ctx.font = "600 16px sans-serif";
    ctx.textAlign = "left";
    const algorithmLabel = String(config?.algorithm ?? "Confluence chart");
    const datasetLabel = String(config?.dataset_name ?? config?.datasetName ?? "");
    ctx.fillText(`${algorithmLabel}${datasetLabel ? ` · ${datasetLabel}` : ""}`.slice(0, 90), 12, 24, out.width - 24);
    ctx.drawImage(canvas, 0, titleHeight);
    ctx.font = "11px monospace";
    ctx.fillStyle = darkExport ? "#D7D5CE" : "#505854";
    const configSummary = config ? `config=${JSON.stringify(config)}` : "config=unavailable";
    const metricsSummary = metrics ? `metrics=${JSON.stringify(metrics)}` : "metrics=unavailable";
    ctx.fillText(configSummary.slice(0, 120), 12, titleHeight + canvas.height + 22, out.width - 24);
    ctx.fillText(`${metricsSummary.slice(0, 90)} · Exported ${new Date().toISOString()} from Confluence ML Lab`, 12, titleHeight + canvas.height + 42, out.width - 24);
    const link = document.createElement("a");
    link.download = "confluence-export.png";
    link.href = out.toDataURL("image/png");
    link.click();
  };

  const exportSVG = () => {
    const canvas = canvasRef?.current;
    if (!canvas) return;
    const dataUrl = canvas.toDataURL("image/png");
    const svgContent = `<svg xmlns="http://www.w3.org/2000/svg" width="${canvas.width}" height="${canvas.height}">
  <image href="${dataUrl}" width="${canvas.width}" height="${canvas.height}"/>
</svg>`;
    const blob = new Blob([svgContent], { type: "image/svg+xml" });
    const link = document.createElement("a");
    link.download = "confluence-export.svg";
    link.href = URL.createObjectURL(blob);
    link.click();
    URL.revokeObjectURL(link.href);
  };

  const exportJSON = () => {
    const data = {
      exportedAt: new Date().toISOString(),
      metrics: metrics ?? null,
      config: config ?? null,
    };
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const link = document.createElement("a");
    link.download = "confluence-export.json";
    link.href = URL.createObjectURL(blob);
    link.click();
    URL.revokeObjectURL(link.href);
  };

  return (
    <div className="flex gap-1" data-ml-export>
      <button onClick={exportPNG} data-export-png className="px-2 py-1.5 rounded-md text-[10px] font-medium border border-border text-foreground hover:bg-accent transition-colors" title="Export as PNG">
        PNG
      </button>
      <button onClick={exportSVG} data-export-svg className="px-2 py-1.5 rounded-md text-[10px] font-medium border border-border text-foreground hover:bg-accent transition-colors" title="Export chart as SVG with an embedded PNG image (real vector output is not available yet)">
        SVG (embedded image)
      </button>
      {(metrics || config) && (
        <button onClick={exportJSON} className="px-2 py-1.5 rounded-md text-[10px] font-medium border border-border text-foreground hover:bg-accent transition-colors" title="Export metrics as JSON">
          JSON
        </button>
      )}
    </div>
  );
}

export function ThemeToggle() {
  const [dark, setDark] = React.useState(false);

  useEffect(() => {
    const isDark = readBrowserThemePreference() === "dark";
    setDark(isDark);
    document.documentElement.classList.toggle("dark", isDark);
  }, []);

  const toggle = () => {
    const next = !dark;
    setDark(next);
    document.documentElement.classList.toggle("dark", next);
    writeBrowserThemePreference(next ? "dark" : "light");
  };

  return (
    <button onClick={toggle} className="px-3 py-1.5 rounded-md text-xs font-medium border border-border text-foreground hover:bg-accent transition-colors">
      {dark ? "Light" : "Dark"}
    </button>
  );
}
