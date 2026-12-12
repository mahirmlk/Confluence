"use client";

import React from "react";

interface CoefficientInspectorProps {
  coefficients: number[];
  intercept: number;
  featureNames: string[];
  modelType: string;
  local?: boolean;
}

export function CoefficientInspector({ coefficients, intercept, featureNames, modelType, local = false }: CoefficientInspectorProps) {
  if (coefficients.length === 0) {
    return (
      <div className="text-xs text-muted-foreground p-3">
        This fitted algorithm does not expose coefficients or impurity-based feature importances.{local ? " Computed locally." : ""}
      </div>
    );
  }

  const maxAbs = Math.max(...coefficients.map(Math.abs), 0.001);

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <h3 className="text-xs font-medium text-foreground">
          {modelType === "linear" ? "Model Coefficients" : "Feature Importance"}{local ? " · local" : ""}
        </h3>
        {modelType === "linear" && (
          <span className="text-[10px] font-mono text-muted-foreground">
            intercept: {intercept.toFixed(3)}
          </span>
        )}
      </div>
      <div className="space-y-1.5">
        {coefficients.map((coef, i) => {
          const name = featureNames[i] || `Feature ${i + 1}`;
          const pct = (Math.abs(coef) / maxAbs) * 100;
          const isPositive = coef >= 0;

          return (
            <div key={i} className="flex items-center gap-2 rounded-sm px-1 -mx-1 transition-colors duration-150 hover:bg-[var(--surface)] motion-reduce:transition-none" title={`${name}: ${modelType === "tree" ? `${(coef * 100).toFixed(1)}%` : coef.toFixed(3)}`}>
              <span className="text-[10px] font-mono text-muted-foreground w-20 truncate">{name}</span>
              <div className="flex-1 h-4 bg-secondary/60 rounded-sm overflow-hidden relative">
                {modelType === "linear" ? (
                  <div className="absolute top-0 bottom-0 left-1/2 w-px bg-border" />
                ) : null}
                <div
                  className="absolute top-0 bottom-0 rounded-sm"
                  style={modelType === "tree"
                    ? { left: 0, width: `${pct}%`, backgroundColor: "var(--primary)" }
                    : isPositive
                    ? { left: "50%", width: `${pct / 2}%`, backgroundColor: "var(--data-blue)" }
                    : { right: "50%", width: `${pct / 2}%`, backgroundColor: "var(--data-red)" }}
                />
              </div>
              <span className="text-[10px] font-mono tabular-nums text-foreground w-14 text-right">
                {modelType === "tree" ? `${(coef * 100).toFixed(1)}%` : coef.toFixed(3)}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
