import type { GrayImage } from "./image-ops";

export type UploadImageFormat = "png" | "jpeg" | "webp";
export type ImageFitMode = "center-crop" | "squash";
export type ImageNormalization = "scale255" | "minmax";
export type ImageAugmentation = "none" | "flip-horizontal" | "invert";

export const MAX_UPLOAD_BYTES = 2 * 1024 * 1024;
export const MAX_UPLOAD_EDGE = 2048;
export const MAX_UPLOAD_PIXELS = MAX_UPLOAD_EDGE * MAX_UPLOAD_EDGE;
export const UPLOAD_TARGET_SIZES = [16, 32, 64] as const;
export const SUPPORTED_UPLOAD_MIME_TYPES = ["image/png", "image/jpeg", "image/webp"] as const;

export interface InspectedImageBytes {
  format: UploadImageFormat;
  width: number;
  height: number;
  byteLength: number;
  /** Marker labels only. Metadata values are deliberately never extracted. */
  metadataMarkers: string[];
}

export interface RgbaImage {
  width: number;
  height: number;
  data: ArrayLike<number>;
}

export interface ImagePreprocessConfig {
  targetSize: (typeof UPLOAD_TARGET_SIZES)[number];
  fit: ImageFitMode;
  normalization: ImageNormalization;
  augmentation: ImageAugmentation;
}

export interface GrayscaleStats {
  min: number;
  max: number;
  mean: number;
  standardDeviation: number;
}

export interface ImagePreprocessResult {
  /** Resized/augmented grayscale image before float normalization (0-255). */
  image: GrayImage;
  /** Normalized float32 values, row-major, length width*height. */
  pixels: number[];
  shape: [number, number, number];
  dtype: "float32";
  inputStats: GrayscaleStats;
  resizedStats: GrayscaleStats;
  outputStats: GrayscaleStats;
  pipeline: string[];
  config: ImagePreprocessConfig;
}

const UPLOAD_MIME_BY_FORMAT: Readonly<Record<UploadImageFormat, string>> = {
  png: "image/png",
  jpeg: "image/jpeg",
  webp: "image/webp",
};

function readUint16Be(bytes: Uint8Array, offset: number): number {
  return (bytes[offset] << 8) | bytes[offset + 1];
}

function readUint32Be(bytes: Uint8Array, offset: number): number {
  return ((bytes[offset] << 24) | (bytes[offset + 1] << 16) | (bytes[offset + 2] << 8) | bytes[offset + 3]) >>> 0;
}

function readUint16Le(bytes: Uint8Array, offset: number): number {
  return bytes[offset] | (bytes[offset + 1] << 8);
}

function readUint32Le(bytes: Uint8Array, offset: number): number {
  return (bytes[offset] | (bytes[offset + 1] << 8) | (bytes[offset + 2] << 16) | (bytes[offset + 3] << 24)) >>> 0;
}

function asciiAt(bytes: Uint8Array, offset: number, length: number): string {
  let value = "";
  for (let index = 0; index < length; index += 1) value += String.fromCharCode(bytes[offset + index]);
  return value;
}

function hasAsciiAt(bytes: Uint8Array, offset: number, text: string): boolean {
  if (offset < 0 || offset + text.length > bytes.length) return false;
  for (let index = 0; index < text.length; index += 1) {
    if (bytes[offset + index] !== text.charCodeAt(index)) return false;
  }
  return true;
}

function hasBytesAt(bytes: Uint8Array, offset: number, expected: readonly number[]): boolean {
  if (offset < 0 || offset + expected.length > bytes.length) return false;
  return expected.every((value, index) => bytes[offset + index] === value);
}

function validateUploadDimensions(width: number, height: number): void {
  if (!Number.isInteger(width) || !Number.isInteger(height)
    || width < 1 || height < 1 || width > MAX_UPLOAD_EDGE || height > MAX_UPLOAD_EDGE
    || width * height > MAX_UPLOAD_PIXELS) {
    throw new RangeError(`Image dimensions must be at most ${MAX_UPLOAD_EDGE}×${MAX_UPLOAD_EDGE} pixels before decoding.`);
  }
}

function inspectPng(bytes: Uint8Array): InspectedImageBytes {
  if (!hasBytesAt(bytes, 0, [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])) {
    throw new RangeError("The file signature is not a PNG image.");
  }
  if (bytes.length < 33 || readUint32Be(bytes, 8) < 13 || asciiAt(bytes, 12, 4) !== "IHDR") {
    throw new RangeError("The PNG header is truncated or missing its IHDR chunk.");
  }
  const width = readUint32Be(bytes, 16);
  const height = readUint32Be(bytes, 20);
  validateUploadDimensions(width, height);

  const metadataMarkers: string[] = [];
  let offset = 8;
  while (offset + 12 <= bytes.length) {
    const length = readUint32Be(bytes, offset);
    const type = asciiAt(bytes, offset + 4, 4);
    if (offset + 12 + length > bytes.length) throw new RangeError("The PNG file contains a truncated chunk.");
    if (type === "eXIf") metadataMarkers.push("PNG eXIf chunk");
    if (type === "tEXt" || type === "zTXt" || type === "iTXt") metadataMarkers.push(`PNG ${type} text chunk`);
    offset += 12 + length;
    if (type === "IEND") break;
  }
  return { format: "png", width, height, byteLength: bytes.length, metadataMarkers };
}

function inspectJpeg(bytes: Uint8Array): InspectedImageBytes {
  if (!hasBytesAt(bytes, 0, [0xff, 0xd8, 0xff])) throw new RangeError("The file signature is not a JPEG image.");
  const startOfFrameMarkers = new Set([
    0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf,
  ]);
  const metadataMarkers: string[] = [];
  let width = 0;
  let height = 0;
  let offset = 2;
  while (offset + 4 <= bytes.length) {
    while (offset < bytes.length && bytes[offset] === 0xff) offset += 1;
    if (offset >= bytes.length) break;
    const marker = bytes[offset];
    offset += 1;
    if (marker === 0xd9) break;
    if (marker >= 0xd0 && marker <= 0xd9) continue;
    if (offset + 2 > bytes.length) break;
    const segmentLength = readUint16Be(bytes, offset);
    if (segmentLength < 2 || offset + segmentLength > bytes.length) {
      throw new RangeError("The JPEG file contains a truncated segment.");
    }
    const payload = offset + 2;
    if (startOfFrameMarkers.has(marker) && !width && !height) {
      if (segmentLength < 7) throw new RangeError("The JPEG start-of-frame segment is truncated.");
      height = readUint16Be(bytes, payload + 1);
      width = readUint16Be(bytes, payload + 3);
    }
    if (marker === 0xe1 && hasBytesAt(bytes, payload, [0x45, 0x78, 0x69, 0x66, 0x00, 0x00])) {
      metadataMarkers.push("JPEG APP1 EXIF segment");
    } else if (marker === 0xe1 && hasAsciiAt(bytes, payload, "http://ns.adobe.com/xap/1.0/")) {
      metadataMarkers.push("JPEG APP1 XMP segment");
    } else if (marker === 0xe2) {
      metadataMarkers.push("JPEG APP2 ICC profile segment");
    }
    offset += segmentLength;
    if (marker === 0xda) break;
  }
  if (!width || !height) throw new RangeError("The JPEG header is missing a start-of-frame segment.");
  validateUploadDimensions(width, height);
  return { format: "jpeg", width, height, byteLength: bytes.length, metadataMarkers };
}

function inspectWebp(bytes: Uint8Array): InspectedImageBytes {
  if (bytes.length < 21 || asciiAt(bytes, 0, 4) !== "RIFF" || asciiAt(bytes, 8, 4) !== "WEBP") {
    throw new RangeError("The file signature is not a WebP image.");
  }
  let width = 0;
  let height = 0;
  const metadataMarkers: string[] = [];
  let offset = 12;
  while (offset + 8 <= bytes.length) {
    const type = asciiAt(bytes, offset, 4);
    const size = readUint32Le(bytes, offset + 4);
    const payload = offset + 8;
    if (payload + size > bytes.length) throw new RangeError("The WebP file contains a truncated chunk.");
    if (!width && !height) {
      if (type === "VP8X" && size >= 10) {
        width = 1 + (bytes[payload + 4] | (bytes[payload + 5] << 8) | (bytes[payload + 6] << 16));
        height = 1 + (bytes[payload + 7] | (bytes[payload + 8] << 8) | (bytes[payload + 9] << 16));
      } else if (type === "VP8 " && size >= 10 && hasBytesAt(bytes, payload + 3, [0x9d, 0x01, 0x2a])) {
        width = readUint16Le(bytes, payload + 6) & 0x3fff;
        height = readUint16Le(bytes, payload + 8) & 0x3fff;
      } else if (type === "VP8L" && size >= 5 && bytes[payload] === 0x2f) {
        const b1 = bytes[payload + 1];
        const b2 = bytes[payload + 2];
        const b3 = bytes[payload + 3];
        const b4 = bytes[payload + 4];
        width = 1 + (((b2 & 0x3f) << 8) | b1);
        height = 1 + (((b4 & 0x0f) << 10) | (b3 << 2) | ((b2 & 0xc0) >> 6));
      }
    }
    if (type === "EXIF") metadataMarkers.push("WebP EXIF chunk");
    if (type === "XMP ") metadataMarkers.push("WebP XMP chunk");
    if (type === "ICCP") metadataMarkers.push("WebP ICC profile chunk");
    offset = payload + size + (size % 2);
  }
  if (!width || !height) throw new RangeError("The WebP header is missing image dimensions.");
  validateUploadDimensions(width, height);
  return { format: "webp", width, height, byteLength: bytes.length, metadataMarkers };
}

/**
 * Validate an uploaded image by its magic bytes and header dimensions before
 * any browser decoder sees it. The declared MIME type is untrusted hints:
 * when present it must agree with the sniffed format.
 */
export function inspectImageBytes(bytes: Uint8Array, declaredMimeType?: string): InspectedImageBytes {
  if (!(bytes instanceof Uint8Array) || bytes.length < 1 || bytes.length > MAX_UPLOAD_BYTES) {
    throw new RangeError(`Image uploads must be between 1 byte and ${MAX_UPLOAD_BYTES / (1024 * 1024)} MiB.`);
  }
  let inspected: InspectedImageBytes;
  if (hasBytesAt(bytes, 0, [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])) inspected = inspectPng(bytes);
  else if (hasBytesAt(bytes, 0, [0xff, 0xd8, 0xff])) inspected = inspectJpeg(bytes);
  else if (bytes.length >= 12 && asciiAt(bytes, 0, 4) === "RIFF" && asciiAt(bytes, 8, 4) === "WEBP") inspected = inspectWebp(bytes);
  else throw new RangeError("Only PNG, JPEG, and WebP image signatures are accepted; SVG and script-bearing files are rejected.");

  const declared = (declaredMimeType ?? "").trim().toLowerCase();
  if (declared && declared !== UPLOAD_MIME_BY_FORMAT[inspected.format]) {
    throw new RangeError(`Declared MIME type ${declared} does not match the ${inspected.format.toUpperCase()} signature.`);
  }
  return inspected;
}

function validateSourceImage(image: GrayImage): void {
  if (!image || typeof image !== "object" || !Array.isArray(image.pixels)
    || !Number.isInteger(image.width) || !Number.isInteger(image.height)
    || image.width < 1 || image.height < 1 || image.width > MAX_UPLOAD_EDGE || image.height > MAX_UPLOAD_EDGE
    || image.width * image.height > MAX_UPLOAD_PIXELS
    || image.pixels.length !== image.width * image.height) {
    throw new RangeError("Source grayscale dimensions or pixel count are outside the upload budget.");
  }
  for (const value of image.pixels) {
    if (typeof value !== "number" || !Number.isFinite(value) || value < 0 || value > 255) {
      throw new RangeError("Grayscale pixels must be finite values in [0, 255].");
    }
  }
}

export function validateImagePreprocessConfig(config: ImagePreprocessConfig): ImagePreprocessConfig {
  if (!config || typeof config !== "object" || Array.isArray(config)
    || Object.keys(config).length !== 4
    || !["targetSize", "fit", "normalization", "augmentation"].every((key) => Object.hasOwn(config, key))
    || !(UPLOAD_TARGET_SIZES as readonly number[]).includes(config.targetSize)
    || !["center-crop", "squash"].includes(config.fit)
    || !["scale255", "minmax"].includes(config.normalization)
    || !["none", "flip-horizontal", "invert"].includes(config.augmentation)) {
    throw new RangeError("Image preprocessing configuration is outside the supported bounds.");
  }
  return { ...config };
}

export function summarizeGrayscale(image: GrayImage): GrayscaleStats {
  validateSourceImage(image);
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  for (const value of image.pixels) {
    min = Math.min(min, value);
    max = Math.max(max, value);
    sum += value;
  }
  const mean = sum / image.pixels.length;
  let squared = 0;
  for (const value of image.pixels) squared += (value - mean) ** 2;
  return { min, max, mean, standardDeviation: Math.sqrt(squared / image.pixels.length) };
}

/**
 * Convert decoded RGBA to grayscale. Semi-transparent pixels are composited
 * over white first, so invisible RGB values cannot become false dark pixels.
 */
export function rgbaToGrayscale(image: RgbaImage): GrayImage {
  if (!image || typeof image !== "object" || !image.data
    || !Number.isInteger(image.width) || !Number.isInteger(image.height)
    || image.width < 1 || image.height < 1 || image.width > MAX_UPLOAD_EDGE || image.height > MAX_UPLOAD_EDGE
    || image.width * image.height > MAX_UPLOAD_PIXELS
    || image.data.length !== image.width * image.height * 4) {
    throw new RangeError("Decoded RGBA dimensions or channel count are outside the upload budget.");
  }
  const pixels = new Array<number>(image.width * image.height);
  for (let index = 0, pixel = 0; pixel < pixels.length; index += 4, pixel += 1) {
    const alpha = image.data[index + 3];
    if (![image.data[index], image.data[index + 1], image.data[index + 2], alpha].every((value) => Number.isFinite(value) && value >= 0 && value <= 255)) {
      throw new RangeError("Decoded RGBA channels must be finite values in [0, 255].");
    }
    const blend = (channel: number) => Math.round((channel * alpha + 255 * (255 - alpha)) / 255);
    const r = blend(image.data[index]);
    const g = blend(image.data[index + 1]);
    const b = blend(image.data[index + 2]);
    pixels[pixel] = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
  }
  return { width: image.width, height: image.height, pixels };
}

export function centerCropSquare(image: GrayImage): GrayImage {
  validateSourceImage(image);
  const side = Math.min(image.width, image.height);
  const x0 = Math.floor((image.width - side) / 2);
  const y0 = Math.floor((image.height - side) / 2);
  const pixels: number[] = [];
  for (let y = y0; y < y0 + side; y += 1) {
    for (let x = x0; x < x0 + side; x += 1) pixels.push(image.pixels[y * image.width + x]);
  }
  return { width: side, height: side, pixels };
}

/** Deterministic center-aligned nearest-neighbor resize to the lab's 64px cap. */
export function resizeNearest(image: GrayImage, width: number, height: number): GrayImage {
  validateSourceImage(image);
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 || width > 64 || height > 64) {
    throw new RangeError("Resized dimensions must be between 1 and 64 pixels per side.");
  }
  const pixels = new Array<number>(width * height);
  for (let y = 0; y < height; y += 1) {
    const sourceY = Math.min(image.height - 1, Math.floor(((y + 0.5) * image.height) / height));
    for (let x = 0; x < width; x += 1) {
      const sourceX = Math.min(image.width - 1, Math.floor(((x + 0.5) * image.width) / width));
      pixels[y * width + x] = image.pixels[sourceY * image.width + sourceX];
    }
  }
  return { width, height, pixels };
}

export function flipHorizontal(image: GrayImage): GrayImage {
  validateSourceImage(image);
  const pixels: number[] = [];
  for (let y = 0; y < image.height; y += 1) {
    for (let x = image.width - 1; x >= 0; x -= 1) pixels.push(image.pixels[y * image.width + x]);
  }
  return { width: image.width, height: image.height, pixels };
}

export function invertGrayscale(image: GrayImage): GrayImage {
  validateSourceImage(image);
  return { width: image.width, height: image.height, pixels: image.pixels.map((value) => 255 - value) };
}

export function normalizeGrayscale(image: GrayImage, normalization: ImageNormalization): number[] {
  validateSourceImage(image);
  if (normalization === "scale255") return image.pixels.map((value) => value / 255);
  if (normalization !== "minmax") throw new RangeError("Unsupported grayscale normalization.");
  const { min, max } = summarizeGrayscale(image);
  if (max === min) return image.pixels.map(() => 0);
  return image.pixels.map((value) => (value - min) / (max - min));
}

/**
 * Run the bounded preprocessing pipeline: optional center crop, deterministic
 * resize, optional flip/invert augmentation, then float normalization.
 */
export function preprocessGrayscale(source: GrayImage, rawConfig: ImagePreprocessConfig): ImagePreprocessResult {
  const config = validateImagePreprocessConfig(rawConfig);
  validateSourceImage(source);
  const inputStats = summarizeGrayscale(source);
  const fitted = config.fit === "center-crop" ? centerCropSquare(source) : source;
  let image = resizeNearest(fitted, config.targetSize, config.targetSize);
  const pipeline = [
    config.fit === "center-crop" ? "center-crop to square" : "squash-resize (aspect ratio changes)",
    `resize ${fitted.width}×${fitted.height} → ${config.targetSize}×${config.targetSize} (nearest)`,
  ];
  if (config.augmentation === "flip-horizontal") {
    image = flipHorizontal(image);
    pipeline.push("augment: flip-horizontal");
  } else if (config.augmentation === "invert") {
    image = invertGrayscale(image);
    pipeline.push("augment: invert (255 − x)");
  }
  const resizedStats = summarizeGrayscale(image);
  const pixels = normalizeGrayscale(image, config.normalization);
  pipeline.push(config.normalization === "scale255" ? "normalize: x / 255 → float32" : "normalize: (x − min) / (max − min) → float32");
  const outputMean = pixels.reduce((sum, value) => sum + value, 0) / pixels.length;
  const outputStandardDeviation = Math.sqrt(pixels.reduce((sum, value) => sum + (value - outputMean) ** 2, 0) / pixels.length);
  return {
    image,
    pixels,
    shape: [image.height, image.width, 1],
    dtype: "float32",
    inputStats,
    resizedStats,
    outputStats: {
      min: pixels.reduce((best, value) => Math.min(best, value), Infinity),
      max: pixels.reduce((best, value) => Math.max(best, value), -Infinity),
      mean: outputMean,
      standardDeviation: outputStandardDeviation,
    },
    pipeline,
    config,
  };
}
