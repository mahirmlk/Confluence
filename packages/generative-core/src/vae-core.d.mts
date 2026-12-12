export declare const VAE_LIMITS: Readonly<{
  muRange: readonly [number, number];
  logvarRange: readonly [number, number];
  decoderSigmaRange: readonly [number, number];
}>;
export declare function klToStandardNormal(mu: number, logvar: number): number;
export declare function reparameterize(mu: number, logvar: number, epsilon: number): number;
export declare function variationalElbo(
  x: number,
  mu: number,
  logvar: number,
  decoderSigma?: number,
): { elbo: number; expectedLogLikelihood: number; kl: number };
export declare function optimizePosterior(
  x: number,
  decoderSigma?: number,
): { mu: number; logvar: number; elbo: number; expectedLogLikelihood: number; kl: number };
