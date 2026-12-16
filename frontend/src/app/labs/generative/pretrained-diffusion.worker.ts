import {
  PRETRAINED_DENOISER_SHA256,
  loadPretrainedDenoiser,
  samplePretrainedDiffusion,
} from "@confluence/generative-core/pretrained-diffusion";
import weightsArtifact from "@confluence/generative-core/pretrained-denoiser-weights";

interface SampleMessage {
  type: "sample";
  seed: number;
  frameEvery: number;
}

interface WorkerScope {
  postMessage(message: unknown): void;
  onmessage: ((event: MessageEvent<unknown>) => void) | null;
}

const worker = self as unknown as WorkerScope;

worker.onmessage = (event: MessageEvent<unknown>) => {
  const message = event.data as Partial<SampleMessage> | null;
  if (!message || typeof message !== "object" || message.type !== "sample") return;
  try {
    const started = Date.now();
    const model = loadPretrainedDenoiser(weightsArtifact);
    const result = samplePretrainedDiffusion(model, {
      seed: message.seed,
      frameEvery: message.frameEvery,
    });
    worker.postMessage({
      type: "result",
      image: result.image,
      frames: result.frames,
      nfe: result.nfe,
      seed: result.seed,
      elapsedMs: Date.now() - started,
      sha256: PRETRAINED_DENOISER_SHA256,
    });
  } catch (error) {
    worker.postMessage({
      type: "error",
      message: (error instanceof Error ? error.message : String(error)).slice(0, 4096),
    });
  }
};
