"use client";

import React, { useState, useEffect, useCallback, useRef } from "react";
import type { CodeResponse } from "@confluence/api-core/client";
import { generateLocalPythonCode } from "@confluence/tools-core/local-python-code";

interface CodeGeneratorProps {
  algorithm: string;
  datasetName: string;
  hyperparameters: Record<string, number>;
  noise: number;
  nSamples: number;
  resolution: number;
}

export function CodeGenerator({ algorithm, datasetName, hyperparameters, noise, nSamples, resolution }: CodeGeneratorProps) {
  const [result, setResult] = useState<CodeResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [copied, setCopied] = useState(false);
  const [localNotice, setLocalNotice] = useState("");
  const generationRef = useRef(0);

  const generateLocally = useCallback(() => {
    const generation = ++generationRef.current;
    setLoading(true);
    setLocalNotice("");
    let generated: ReturnType<typeof generateLocalPythonCode>;
    try {
      generated = generateLocalPythonCode({ algorithm, datasetName, hyperparameters, noise, nSamples, resolution });
    } catch (cause) {
      setResult(null);
      setLocalNotice(cause instanceof Error ? cause.message : "The local code generator could not represent these parameters.");
      if (generation === generationRef.current) setLoading(false);
      return;
    }
    if (generated.supported && typeof generated.code === "string" && generated.code.length > 0) {
      setResult({ code: generated.code, language: generated.language });
      setLocalNotice("Generated in this browser from the current seeded dataset and estimator configuration.");
    } else if (generated.supported) {
      setResult(null);
      setLocalNotice("The local generator did not return a complete Python source file.");
    } else {
      setResult(null);
      setLocalNotice(generated.reason);
    }
    if (generation === generationRef.current) setLoading(false);
  }, [algorithm, datasetName, hyperparameters, noise, nSamples, resolution]);

  useEffect(() => {
    const timer = setTimeout(generateLocally, 150);
    const generationRefAtCleanup = generationRef;
    return () => { clearTimeout(timer); generationRefAtCleanup.current++; };
  }, [generateLocally]);

  const handleCopy = async () => {
    if (result) {
      await navigator.clipboard.writeText(result.code);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const handleDownload = () => {
    if (!result) return;
    const blob = new Blob([result.code], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${algorithm.replace(/\s+/g, "_")}_model.py`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-medium text-foreground">Code Generator</h3>
        <div className="flex gap-1">
          <button onClick={handleCopy}
            className="px-2 py-1 rounded border border-border text-[10px] font-medium hover:bg-accent transition-colors">
            {copied ? "Copied!" : "Copy"}
          </button>
          <button onClick={handleDownload}
            className="px-2 py-1 rounded border border-border text-[10px] font-medium hover:bg-accent transition-colors">
            Download
          </button>
        </div>
      </div>

      <div className="text-[10px] text-muted-foreground">
        Python reproduction setup for {algorithm} on {datasetName}
      </div>
      {localNotice && <p className="text-[10px] text-muted-foreground" role="status">{localNotice}</p>}

      {loading ? (
        <div className="text-xs text-muted-foreground animate-pulse py-4">Generating code...</div>
      ) : result ? (
        <pre className="bg-muted rounded-lg p-4 text-[11px] font-mono overflow-x-auto leading-relaxed max-h-96 overflow-y-auto">
          <code>{result.code}</code>
        </pre>
      ) : null}
    </div>
  );
}
