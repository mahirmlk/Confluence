export interface ChainRuleInspection {
  x: number;
  w: number;
  b: number;
  target: number;
  lr: number;
  activation: string;
  preActivation: number;
  z: number;
  error: number;
  loss: number;
  localDerivatives: {
    dLossDZ: number;
    dActivationDPre: number;
    dPreDW: number;
    dPreDB: number;
    dPreDX: number;
  };
  gradients: { dLdW: number; dLdB: number; dLdX: number };
  finiteDifferenceGradW: number;
  finiteDifferenceDeviation: number;
  gradientStep: { nextW: number; nextB: number; nextLoss: number; lossDelta: number };
  isDeadRelu: boolean;
}

export function inspectChainRule(request: {
  x: number; w: number; b: number; target: number; lr: number; activation: string;
}): ChainRuleInspection;
export const CHAIN_RULE_ACTIVATIONS: readonly string[];
export const CHAIN_RULE_LIMITS: Readonly<{ bound: 5; maxLearningRate: 1 }>;
