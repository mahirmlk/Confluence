"use client";

import React from "react";
import { useAppStore } from "@/lib/store";
import { API_URL } from "@/lib/config";
import { LocalMlWorkerClient } from "@/lib/compute/local-ml";
import { PyodideRunCoordinator } from "@/lib/compute/pyodide-run-coordinator";

interface RecommendPanelProps {
  onAlgorithmSelect: (name: string) => void;
}

interface Recommendation {
  name: string;
  label: string;
  confidence?: number | null;
  reason: string;
}

const DEFAULT_RECOMMENDATIONS: Recommendation[] = [
  { name: "random-forest", label: "Random Forest", reason: "A useful nonlinear baseline to compare" },
  { name: "gradient-boosting", label: "Gradient Boosting", reason: "Compare a sequential tree ensemble on this data" },
  { name: "logistic-regression", label: "Logistic Regression", reason: "A fast, interpretable baseline" },
];

function parseRecommendations(value: unknown): Recommendation[] {
  if (!Array.isArray(value) || value.length > 5) throw new Error("The recommendation result is not a bounded list.");
  return value.map((item) => {
    if (typeof item !== "object" || item === null || Array.isArray(item)) throw new Error("A recommendation entry has an invalid shape.");
    const row = item as Record<string, unknown>;
    if (Object.keys(row).sort().join(",") !== "confidence,label,name,reason"
      || typeof row.name !== "string" || !/^[a-z0-9-]{1,64}$/.test(row.name)
      || typeof row.label !== "string" || row.label.length < 1 || row.label.length > 100
      || typeof row.reason !== "string" || row.reason.length < 1 || row.reason.length > 300
      || row.confidence !== null) {
      throw new Error("Recommendation results must contain qualitative reasons and no confidence score.");
    }
    return { name: row.name, label: row.label, reason: row.reason, confidence: null };
  });
}

export function RecommendPanel({ onAlgorithmSelect }: RecommendPanelProps) {
  const { datasetName, noise, nSamples } = useAppStore();
  const [recommendations, setRecommendations] = React.useState<Recommendation[]>(DEFAULT_RECOMMENDATIONS);
  const [loading, setLoading] = React.useState(false);
  const [message, setMessage] = React.useState("");
  const [error, setError] = React.useState<string | null>(null);
  const clientRef = React.useRef<LocalMlWorkerClient | null>(null);
  const coordinatorRef = React.useRef<PyodideRunCoordinator | null>(null);
  const requestIdRef = React.useRef<string | null>(null);

  React.useEffect(() => () => {
    if (requestIdRef.current) void coordinatorRef.current?.cancel(requestIdRef.current);
    clientRef.current?.dispose();
  }, []);

  const analyzeLocally = async () => {
    if (requestIdRef.current) void coordinatorRef.current?.cancel(requestIdRef.current);
    setLoading(true);
    setError(null);
    setMessage("Starting local analysis…");
    try {
      const client = clientRef.current ?? (clientRef.current = new LocalMlWorkerClient());
      const coordinator = coordinatorRef.current ?? (coordinatorRef.current = new PyodideRunCoordinator(client));
      const run = coordinator.start<{ recommendations: Recommendation[] }>({
        operation: "recommendations", dataset_name: datasetName, n_samples: nSamples, noise,
      }, setMessage);
      requestIdRef.current = run.requestId;
      const output = await run.promise;
      setRecommendations(parseRecommendations(output.result.recommendations));
      setMessage(`Qualitative dataset-shape rules · Pyodide ${output.provenance.pyodide_version} · seed 42.`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      requestIdRef.current = null;
      setLoading(false);
    }
  };

  const fetchRecommendations = async () => {
    setLoading(true);
    try {
      const res = await fetch(`${API_URL}/api/datasets/recommend`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dataset_name: datasetName, n_samples: nSamples, noise }),
      });
      if (res.ok) {
        const data = await res.json();
        setRecommendations(parseRecommendations(data.recommendations));
        setMessage("Qualitative dataset-shape rules · existing server fallback.");
        setError(null);
      } else {
        setError("Server recommendations could not be loaded.");
      }
    } catch { setError("Server recommendations could not be loaded."); }
    finally { setLoading(false); }
  };

  return (
    <div className="space-y-3" aria-busy={loading}>
      <div className="flex items-center justify-between">
        <h3 className="text-xs font-medium text-foreground">Recommended</h3>
        <div className="flex gap-2">
          <button onClick={analyzeLocally} disabled={loading} className="text-[10px] text-muted-foreground hover:text-foreground">
            {loading ? "Analyzing…" : "Analyze locally"}
          </button>
          <button onClick={fetchRecommendations} disabled={loading} className="text-[10px] text-muted-foreground hover:text-foreground">
            Server fallback
          </button>
        </div>
      </div>
      {message && <p className="text-[10px] text-muted-foreground" role="status">{message}</p>}
      {error && <p className="text-[10px] text-destructive" role="alert">{error}</p>}
      <div className="space-y-2">
        {recommendations.map((rec) => (
          <button
            key={rec.name}
            onClick={() => onAlgorithmSelect(rec.name)}
            className="w-full text-left rounded-lg border border-border bg-card p-2.5 hover:border-primary/50 transition-colors"
          >
            <div className="flex items-center justify-between mb-1">
              <span className="text-xs font-medium text-foreground">{rec.label}</span>
              <span className="text-[10px] text-muted-foreground">Rule of thumb</span>
            </div>
            <p className="text-[10px] text-muted-foreground leading-relaxed">{rec.reason}</p>
          </button>
        ))}
      </div>
    </div>
  );
}
