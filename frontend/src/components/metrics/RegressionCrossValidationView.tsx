"use client";

import React from "react";
import type { RegressionCrossValidationResponse } from "@confluence/api-core/client";

interface RegressionCrossValidationViewProps {
  result: RegressionCrossValidationResponse;
  local: boolean;
}

function score(value: number): string {
  return Number.isFinite(value) ? value.toFixed(4) : "Unavailable";
}

/** Render the regression API's real R²/MSE folds without pretending they are classifier surfaces. */
export function RegressionCrossValidationView({ result, local }: RegressionCrossValidationViewProps) {
  return (
    <section className="space-y-4" aria-labelledby="regression-cv-title">
      <header className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 id="regression-cv-title" className="text-sm font-semibold text-foreground">
          Regression cross-validation{local ? " · computed locally" : ""}
        </h2>
        <p className="font-mono text-xs text-muted-foreground">
          Mean R² {score(result.mean_r2)} · fold SD {score(result.std_r2)}
        </p>
      </header>
      <p className="text-xs leading-5 text-muted-foreground">
        Each fold fits a fresh regressor on its training rows and reports R² and mean squared error on the held-out fold. The displayed standard deviation describes these folds; folds overlap in training data and are not independent datasets or a confidence interval.
      </p>
      <div className="overflow-x-auto rounded-lg border border-border">
        <table className="w-full text-left text-xs">
          <caption className="sr-only">Regression metrics for each shuffled cross-validation fold</caption>
          <thead className="bg-secondary/60 text-muted-foreground">
            <tr>
              <th scope="col" className="px-3 py-2">Fold</th>
              <th scope="col" className="px-3 py-2">R²</th>
              <th scope="col" className="px-3 py-2">Mean squared error</th>
            </tr>
          </thead>
          <tbody>
            {result.folds.map((fold) => (
              <tr key={fold.fold} className="border-t border-border transition-colors duration-150 hover:bg-[var(--surface)] motion-reduce:transition-none">
                <th scope="row" className="px-3 py-2 font-medium tabular-nums">{fold.fold}</th>
                <td className="px-3 py-2 font-mono tabular-nums">{score(fold.r2)}</td>
                <td className="px-3 py-2 font-mono tabular-nums">{score(fold.mse)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
