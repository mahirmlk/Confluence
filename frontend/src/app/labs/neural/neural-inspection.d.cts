type Sample = { x: number; y: number; label: 0 | 1; id: number };
type WeightTensor = { shape: number[]; values: number[] };
type LayerWeights = { name: string; weights: WeightTensor[] };

declare const inspection: {
  inspectSample(weights: LayerWeights[], sample: Sample): {
    hiddenPreactivation: number[];
    hiddenActivation: number[];
    logit: number;
    probability: number;
    target: number;
    loss: number;
    gradients: {
      output_delta: number;
      hidden_delta: number[];
      hidden_kernel: number[];
      hidden_bias: number[];
      output_kernel: number[];
      output_bias: number[];
    };
    gradient_norms: number[];
  };
  predictProbability(weights: LayerWeights[], x: number, y: number): number;
};

export = inspection;
