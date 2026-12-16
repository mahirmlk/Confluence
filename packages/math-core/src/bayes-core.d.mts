export interface BayesInspection {
  prevalence: number;
  sensitivity: number;
  specificity: number;
  pPositive: number;
  pNegative: number;
  ppv: number | null;
  npv: number | null;
  priorOdds: number;
  likelihoodRatioPositive: number | null;
  likelihoodRatioNegative: number | null;
  posteriorOddsPositive: number | null;
  frequencyTable: {
    population: number;
    truePositives: number;
    falsePositives: number;
    falseNegatives: number;
    trueNegatives: number;
  };
}

export function inspectBayes(prevalence: number, sensitivity: number, specificity: number): BayesInspection;
export const BAYES_LIMITS: Readonly<{ population: 10000 }>;
