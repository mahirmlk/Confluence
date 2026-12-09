export interface GrayImage {
  width: number;
  height: number;
  pixels: number[];
}

export interface BinaryMask {
  width: number;
  height: number;
  pixels: number[];
}

export interface FeatureMap {
  width: number;
  height: number;
  pixels: number[];
}

export interface SegmentationMetrics {
  truePositive: number;
  falsePositive: number;
  falseNegative: number;
  trueNegative: number;
  pixelAccuracy: number;
  iou: number | null;
  dice: number | null;
}

export interface ComponentBox {
  xMin: number;
  yMin: number;
  xMaxExclusive: number;
  yMaxExclusive: number;
  area: number;
}

export type VisionKernelName = "edge-x" | "edge-y" | "blur" | "identity";
export const VISION_EXPERIMENT_CONTENT_VERSION = "p5-cv01-01";
export const VISION_KERNELS: Readonly<Record<VisionKernelName, { title: string; values: number[][] }>> = Object.freeze({
  "edge-x": { title: "Sobel x", values: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]] },
  "edge-y": { title: "Sobel y", values: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]] },
  blur: { title: "Box blur", values: [[1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9]] },
  identity: { title: "Identity center", values: [[0, 0, 0], [0, 1, 0], [0, 0, 0]] },
});

export const MAX_IMAGE_EDGE = 64;
export const MAX_IMAGE_PIXELS = MAX_IMAGE_EDGE * MAX_IMAGE_EDGE;

function validateDimensions(width: number, height: number): void {
  if (!Number.isInteger(width) || !Number.isInteger(height)
    || width < 1 || height < 1 || width > MAX_IMAGE_EDGE || height > MAX_IMAGE_EDGE
    || width * height > MAX_IMAGE_PIXELS) {
    throw new RangeError(`Image dimensions must be 1–${MAX_IMAGE_EDGE} pixels per side.`);
  }
}

export function validateGrayImage(image: GrayImage): void {
  if (!image || typeof image !== "object" || !Array.isArray(image.pixels)) {
    throw new RangeError("An image must provide numeric width, height and a pixel array.");
  }
  validateDimensions(image.width, image.height);
  if (image.pixels.length !== image.width * image.height) {
    throw new RangeError("Grayscale pixels must contain one finite value in [0, 255] per image location.");
  }
  for (let index = 0; index < image.pixels.length; index += 1) {
    const value = image.pixels[index];
    if (typeof value !== "number" || !Number.isFinite(value) || value < 0 || value > 255) {
      throw new RangeError("Grayscale pixels must contain one finite value in [0, 255] per image location.");
    }
  }
}

export function validateBinaryMask(mask: BinaryMask): void {
  if (!mask || typeof mask !== "object" || !Array.isArray(mask.pixels)) {
    throw new RangeError("A mask must provide numeric width, height and a pixel array.");
  }
  validateDimensions(mask.width, mask.height);
  if (mask.pixels.length !== mask.width * mask.height) {
    throw new RangeError("A binary mask must contain only 0 or 1 values, one per image location.");
  }
  for (let index = 0; index < mask.pixels.length; index += 1) {
    if (mask.pixels[index] !== 0 && mask.pixels[index] !== 1) {
      throw new RangeError("A binary mask must contain only 0 or 1 values, one per image location.");
    }
  }
}

function validateFeatureMap(map: FeatureMap): void {
  if (!map || typeof map !== "object" || !Array.isArray(map.pixels)) {
    throw new RangeError("A feature map must provide numeric width, height and a value array.");
  }
  validateDimensions(map.width, map.height);
  if (map.pixels.length !== map.width * map.height) {
    throw new RangeError("Feature maps must contain one finite value per spatial location.");
  }
  for (let index = 0; index < map.pixels.length; index += 1) {
    if (typeof map.pixels[index] !== "number" || !Number.isFinite(map.pixels[index])) {
      throw new RangeError("Feature maps must contain one finite value per spatial location.");
    }
  }
}

export function makeSyntheticImage(): GrayImage {
  const width = 9;
  const height = 9;
  const pixels = Array(width * height).fill(12) as number[];
  for (let y = 2; y <= 6; y += 1) {
    for (let x = 2; x <= 6; x += 1) pixels[y * width + x] = 96;
  }
  for (let y = 3; y <= 5; y += 1) {
    for (let x = 3; x <= 5; x += 1) pixels[y * width + x] = 210;
  }
  return { width, height, pixels };
}

/** Ground truth marks the 3×3 bright square; the dim 5×5 halo is background. */
export function makeSyntheticGroundTruth(): BinaryMask {
  const width = 9;
  const height = 9;
  const pixels = Array(width * height).fill(0) as number[];
  for (let y = 3; y <= 5; y += 1) {
    for (let x = 3; x <= 5; x += 1) pixels[y * width + x] = 1;
  }
  return { width, height, pixels };
}

export function convolveValid(
  image: GrayImage,
  kernel: number[][],
  options: { stride?: number; dilation?: number } = {},
): FeatureMap {
  validateGrayImage(image);
  if (!Array.isArray(kernel) || kernel.length < 1 || kernel.length > 7
    || !kernel.every((row) => Array.isArray(row) && row.length === kernel[0]?.length && row.length >= 1 && row.length <= 7)
    || !kernel.flat().every(Number.isFinite)) {
    throw new RangeError("Kernel must be a finite rectangular matrix no larger than 7×7.");
  }
  const stride = options.stride ?? 1;
  const dilation = options.dilation ?? 1;
  if (!Number.isInteger(stride) || stride < 1 || stride > 4 || !Number.isInteger(dilation) || dilation < 1 || dilation > 3) {
    throw new RangeError("Stride must be 1–4 and dilation must be 1–3.");
  }
  const effectiveHeight = (kernel.length - 1) * dilation + 1;
  const effectiveWidth = (kernel[0].length - 1) * dilation + 1;
  if (effectiveHeight > image.height || effectiveWidth > image.width) {
    throw new RangeError("Effective kernel dimensions exceed the image with valid padding.");
  }
  const width = Math.floor((image.width - effectiveWidth) / stride) + 1;
  const height = Math.floor((image.height - effectiveHeight) / stride) + 1;
  const pixels: number[] = [];
  for (let outY = 0; outY < height; outY += 1) {
    for (let outX = 0; outX < width; outX += 1) {
      let sum = 0;
      for (let kernelY = 0; kernelY < kernel.length; kernelY += 1) {
        for (let kernelX = 0; kernelX < kernel[0].length; kernelX += 1) {
          const imageY = outY * stride + kernelY * dilation;
          const imageX = outX * stride + kernelX * dilation;
          sum += image.pixels[imageY * image.width + imageX] * kernel[kernelY][kernelX];
        }
      }
      pixels.push(sum);
    }
  }
  return { width, height, pixels };
}

export function relu(image: FeatureMap): FeatureMap {
  validateFeatureMap(image);
  return { ...image, pixels: image.pixels.map((value) => Math.max(0, value)) };
}

export function maxPoolValid(image: FeatureMap, window = 2, stride = window): FeatureMap {
  validateFeatureMap(image);
  if (!Number.isInteger(window) || window < 1 || window > 4 || !Number.isInteger(stride) || stride < 1 || stride > 4
    || window > image.width || window > image.height) {
    throw new RangeError("Pooling window and stride must be positive integers no larger than 4 and fit the feature map.");
  }
  const width = Math.floor((image.width - window) / stride) + 1;
  const height = Math.floor((image.height - window) / stride) + 1;
  const pixels: number[] = [];
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let maximum = -Infinity;
      for (let row = 0; row < window; row += 1) {
        for (let col = 0; col < window; col += 1) {
          maximum = Math.max(maximum, image.pixels[(y * stride + row) * image.width + x * stride + col]);
        }
      }
      pixels.push(maximum);
    }
  }
  return { width, height, pixels };
}

export function thresholdMask(image: GrayImage, threshold: number): BinaryMask {
  validateGrayImage(image);
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 255) throw new RangeError("Threshold must be in [0, 255].");
  return { width: image.width, height: image.height, pixels: image.pixels.map((value) => value >= threshold ? 1 : 0) };
}

export function compareMasks(predicted: BinaryMask, truth: BinaryMask): SegmentationMetrics {
  validateBinaryMask(predicted);
  validateBinaryMask(truth);
  if (predicted.width !== truth.width || predicted.height !== truth.height) throw new RangeError("Predicted and reference masks must have the same dimensions.");
  let truePositive = 0;
  let falsePositive = 0;
  let falseNegative = 0;
  let trueNegative = 0;
  for (let index = 0; index < predicted.pixels.length; index += 1) {
    const prediction = predicted.pixels[index];
    const expected = truth.pixels[index];
    if (prediction === 1 && expected === 1) truePositive += 1;
    else if (prediction === 1) falsePositive += 1;
    else if (expected === 1) falseNegative += 1;
    else trueNegative += 1;
  }
  const union = truePositive + falsePositive + falseNegative;
  const diceDenominator = 2 * truePositive + falsePositive + falseNegative;
  return {
    truePositive,
    falsePositive,
    falseNegative,
    trueNegative,
    pixelAccuracy: (truePositive + trueNegative) / predicted.pixels.length,
    iou: union ? truePositive / union : null,
    dice: diceDenominator ? (2 * truePositive) / diceDenominator : null,
  };
}

/** Four-connected component detection; boxes use [min, max) pixel coordinates. */
export function detectComponents(mask: BinaryMask): ComponentBox[] {
  validateBinaryMask(mask);
  const visited = new Uint8Array(mask.pixels.length);
  const components: ComponentBox[] = [];
  for (let index = 0; index < mask.pixels.length; index += 1) {
    if (!mask.pixels[index] || visited[index]) continue;
    const queue = [index];
    visited[index] = 1;
    let head = 0;
    let xMin = mask.width;
    let yMin = mask.height;
    let xMax = -1;
    let yMax = -1;
    while (head < queue.length) {
      const current = queue[head++];
      const x = current % mask.width;
      const y = Math.floor(current / mask.width);
      xMin = Math.min(xMin, x);
      yMin = Math.min(yMin, y);
      xMax = Math.max(xMax, x);
      yMax = Math.max(yMax, y);
      const neighbors = [
        ...(x > 0 ? [current - 1] : []),
        ...(x + 1 < mask.width ? [current + 1] : []),
        ...(y > 0 ? [current - mask.width] : []),
        ...(y + 1 < mask.height ? [current + mask.width] : []),
      ];
      for (const neighbor of neighbors) {
        if (mask.pixels[neighbor] && !visited[neighbor]) {
          visited[neighbor] = 1;
          queue.push(neighbor);
        }
      }
    }
    components.push({ xMin, yMin, xMaxExclusive: xMax + 1, yMaxExclusive: yMax + 1, area: queue.length });
  }
  return components.sort((left, right) => right.area - left.area || left.yMin - right.yMin || left.xMin - right.xMin);
}

export interface VisionExperimentConfig {
  operation: "preview";
  kernel: VisionKernelName;
  stride: 1 | 2;
  threshold: number;
}

export interface VisionExperimentResult {
  image: GrayImage;
  truth: BinaryMask;
  rawFeature: FeatureMap;
  activated: FeatureMap;
  pooled: FeatureMap;
  mask: BinaryMask;
  metrics: SegmentationMetrics;
  components: ComponentBox[];
}

/** Recompute the bounded fixed-fixture vision pipeline without worker transport metadata. */
export function runVisionExperiment(config: VisionExperimentConfig): VisionExperimentResult {
  if (!config || typeof config !== "object" || Array.isArray(config)
    || Object.getPrototypeOf(config) !== Object.prototype
    || Object.keys(config).length !== 4
    || !["operation", "kernel", "stride", "threshold"].every((key) => Object.hasOwn(config, key))
    || config.operation !== "preview" || !Object.hasOwn(VISION_KERNELS, config.kernel)
    || (config.stride !== 1 && config.stride !== 2)
    || !Number.isInteger(config.threshold) || config.threshold < 0 || config.threshold > 255) {
    throw new RangeError("Vision configuration is outside the fixed fixture's kernel, stride, or threshold bounds.");
  }
  const image = makeSyntheticImage();
  const truth = makeSyntheticGroundTruth();
  const rawFeature = convolveValid(image, VISION_KERNELS[config.kernel].values, { stride: config.stride });
  const activated = relu(rawFeature);
  const pooled = maxPoolValid(activated, 2, 2);
  const mask = thresholdMask(image, config.threshold);
  return {
    image,
    truth,
    rawFeature,
    activated,
    pooled,
    mask,
    metrics: compareMasks(mask, truth),
    components: detectComponents(mask),
  };
}
