import assert from "node:assert/strict";
import test from "node:test";
import {
  MAX_UPLOAD_BYTES,
  MAX_UPLOAD_EDGE,
  centerCropSquare,
  inspectImageBytes,
  normalizeGrayscale,
  preprocessGrayscale,
  resizeNearest,
  rgbaToGrayscale,
  validateImagePreprocessConfig,
} from "@confluence/vision-core/image-upload-core";

function u32be(value) {
  return [(value >>> 24) & 255, (value >>> 16) & 255, (value >>> 8) & 255, value & 255];
}

function u16be(value) {
  return [(value >>> 8) & 255, value & 255];
}

function u24le(value) {
  return [value & 255, (value >>> 8) & 255, (value >>> 16) & 255];
}

function u32le(value) {
  return [value & 255, (value >>> 8) & 255, (value >>> 16) & 255, (value >>> 24) & 255];
}

function ascii(text) {
  return [...text].map((char) => char.charCodeAt(0));
}

function pngChunk(type, payload) {
  return [...u32be(payload.length), ...ascii(type), ...payload, 0, 0, 0, 0];
}

function pngBytes(width, height, extraChunks = []) {
  const ihdr = [...u32be(width), ...u32be(height), 8, 2, 0, 0, 0];
  return new Uint8Array([
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
    ...pngChunk("IHDR", ihdr),
    ...extraChunks.flatMap(([type, payload]) => pngChunk(type, payload)),
    ...pngChunk("IEND", []),
  ]);
}

function jpegSegment(marker, payload) {
  return [0xff, marker, ...u16be(payload.length + 2), ...payload];
}

function jpegBytes(width, height, { exif = false } = {}) {
  const segments = [0xff, 0xd8];
  if (exif) segments.push(...jpegSegment(0xe1, [...ascii("Exif\0\0"), ...ascii("GPSSECRET")]));
  segments.push(...jpegSegment(0xc0, [8, ...u16be(height), ...u16be(width), 1, 1, 0x11, 0]));
  segments.push(0xff, 0xd9);
  return new Uint8Array(segments);
}

function webpChunk(type, payload) {
  const padded = payload.length % 2 ? [...payload, 0] : payload;
  return [...ascii(type), ...u32le(payload.length), ...padded];
}

function webpBytes(width, height, { exif = false } = {}) {
  const body = [
    ...ascii("WEBP"),
    ...webpChunk("VP8X", [0, 0, 0, 0, ...u24le(width - 1), ...u24le(height - 1)]),
    ...(exif ? webpChunk("EXIF", ascii("GPSSECRET")) : []),
  ];
  return new Uint8Array([...ascii("RIFF"), ...u32le(body.length), ...body]);
}

test("upload inspection trusts magic bytes and header dimensions, not MIME or filename", () => {
  assert.deepEqual(inspectImageBytes(pngBytes(640, 480), "image/png"), {
    format: "png",
    width: 640,
    height: 480,
    byteLength: pngBytes(640, 480).length,
    metadataMarkers: [],
  });
  assert.equal(inspectImageBytes(jpegBytes(320, 200), "image/jpeg").format, "jpeg");
  assert.equal(inspectImageBytes(webpBytes(1024, 768), "image/webp").width, 1024);
  assert.throws(() => inspectImageBytes(pngBytes(10, 10), "image/jpeg"), /does not match/);
  assert.throws(() => inspectImageBytes(new TextEncoder().encode("<svg onload=alert(1)>"), "image/svg+xml"), /Only PNG, JPEG, and WebP/);
  assert.throws(() => inspectImageBytes(pngBytes(MAX_UPLOAD_EDGE + 1, 1), "image/png"), /at most 2048/);
  assert.throws(() => inspectImageBytes(new Uint8Array(MAX_UPLOAD_BYTES + 1), "image/png"), /MiB/);
  assert.throws(() => inspectImageBytes(new Uint8Array(0), "image/png"), /between 1 byte/);
  assert.throws(() => inspectImageBytes(jpegBytes(0, 10), "image/jpeg"), /missing a start-of-frame/);
});

test("metadata scan reports marker types only and never returns embedded values", () => {
  const png = inspectImageBytes(pngBytes(4, 4, [["eXIf", ascii("GPSSECRET")], ["tEXt", ascii("PRIVATE")]]), "image/png");
  assert.deepEqual(png.metadataMarkers, ["PNG eXIf chunk", "PNG tEXt text chunk"]);
  const jpeg = inspectImageBytes(jpegBytes(4, 4, { exif: true }), "image/jpeg");
  assert.deepEqual(jpeg.metadataMarkers, ["JPEG APP1 EXIF segment"]);
  const webp = inspectImageBytes(webpBytes(4, 4, { exif: true }), "image/webp");
  assert.deepEqual(webp.metadataMarkers, ["WebP EXIF chunk"]);
  for (const inspected of [png, jpeg, webp]) {
    assert.doesNotMatch(JSON.stringify(inspected), /GPSSECRET|PRIVATE/, "private metadata values stay out of the inspection result");
  }
  const truncated = pngBytes(4, 4).slice(0, 24);
  assert.throws(() => inspectImageBytes(truncated, "image/png"), /truncated|IHDR/);
});

test("RGBA conversion composites alpha over white before BT.601 luma", () => {
  const gray = rgbaToGrayscale({
    width: 3,
    height: 1,
    data: [
      255, 0, 0, 255,
      0, 0, 0, 0,
      0, 255, 0, 128,
    ],
  });
  assert.deepEqual(gray, { width: 3, height: 1, pixels: [76, 255, 202] });
  assert.throws(() => rgbaToGrayscale({ width: 1, height: 1, data: [0, 0, 0] }), /channel count/);
  assert.throws(() => rgbaToGrayscale({ width: 1, height: 1, data: [0, 0, 0, 999] }), /channels/);
});

test("center crop, squash resize, flips, inversion, and normalization are exact", () => {
  const source = { width: 4, height: 2, pixels: [0, 40, 80, 120, 160, 200, 240, 255] };
  assert.deepEqual(centerCropSquare(source), { width: 2, height: 2, pixels: [40, 80, 200, 240] });
  assert.deepEqual(resizeNearest(source, 2, 2), { width: 2, height: 2, pixels: [40, 120, 200, 255] });
});

test("preprocessing pipeline validates config and computes hand-checkable outputs", () => {
  const source = { width: 4, height: 2, pixels: [0, 40, 80, 120, 160, 200, 240, 255] };
  assert.throws(() => validateImagePreprocessConfig({ targetSize: 24, fit: "squash", normalization: "scale255", augmentation: "none" }), /outside the supported bounds/);
  assert.throws(() => validateImagePreprocessConfig({ targetSize: 32, fit: "squash", normalization: "scale255", augmentation: "none", seed: 1 }), /outside the supported bounds/);

  const squash = preprocessGrayscale(source, {
    targetSize: 16,
    fit: "squash",
    normalization: "minmax",
    augmentation: "flip-horizontal",
  });
  assert.deepEqual(squash.shape, [16, 16, 1]);
  assert.equal(squash.dtype, "float32");
  assert.equal(squash.pixels.length, 256);
  assert.equal(squash.outputStats.min, 0);
  assert.equal(squash.outputStats.max, 1);
  assert.equal(squash.inputStats.mean, 136.875);
  assert.deepEqual(squash.pipeline, [
    "squash-resize (aspect ratio changes)",
    "resize 4×2 → 16×16 (nearest)",
    "augment: flip-horizontal",
    "normalize: (x − min) / (max − min) → float32",
  ]);

  const inverted = preprocessGrayscale(source, {
    targetSize: 16,
    fit: "center-crop",
    normalization: "scale255",
    augmentation: "invert",
  });
  assert.equal(inverted.image.width, 16);
  assert.ok(inverted.pixels.every((value) => value >= 0 && value <= 1));
  assert.deepEqual(normalizeGrayscale({ width: 2, height: 1, pixels: [77, 77] }, "minmax"), [0, 0], "constant images normalize to zero instead of dividing by zero");
});
