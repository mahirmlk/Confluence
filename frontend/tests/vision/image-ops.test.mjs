import assert from "node:assert/strict";
import test from "node:test";
import {
  compareMasks,
  convolveValid,
  detectComponents,
  makeSyntheticGroundTruth,
  makeSyntheticImage,
  maxPoolValid,
  relu,
  thresholdMask,
  validateGrayImage,
} from "../../src/lib/vision/image-ops.ts";

test("valid correlation uses the stated kernel orientation and output shape", () => {
  const image = { width: 3, height: 3, pixels: [1, 2, 3, 4, 5, 6, 7, 8, 9] };
  const sobelX = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]];
  const sobelY = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]];
  assert.deepEqual(convolveValid(image, sobelX), { width: 1, height: 1, pixels: [8] });
  assert.deepEqual(convolveValid(image, sobelY), { width: 1, height: 1, pixels: [24] });
  assert.deepEqual(convolveValid(image, [[1, 0], [0, -1]]), { width: 2, height: 2, pixels: [-4, -4, -4, -4] });
});

test("stride and dilation obey the valid-padding shape formula", () => {
  const image = { width: 5, height: 5, pixels: Array.from({ length: 25 }, (_, index) => index + 1) };
  const identityCenter = [[0, 0, 0], [0, 1, 0], [0, 0, 0]];
  assert.deepEqual(convolveValid(image, identityCenter, { stride: 2 }), { width: 2, height: 2, pixels: [7, 9, 17, 19] });
  assert.deepEqual(convolveValid(image, identityCenter, { dilation: 2 }), { width: 1, height: 1, pixels: [13] });
});

test("ReLU and max pool compute their actual values", () => {
  const signed = { width: 2, height: 2, pixels: [-2, 0, 3, 5] };
  const activated = relu(signed);
  assert.deepEqual(activated.pixels, [0, 0, 3, 5]);
  assert.deepEqual(maxPoolValid(activated), { width: 1, height: 1, pixels: [5] });
});

test("synthetic threshold segmentation reports exact overlap and component box", () => {
  const image = makeSyntheticImage();
  const truth = makeSyntheticGroundTruth();
  const exactMask = thresholdMask(image, 128);
  const exact = compareMasks(exactMask, truth);
  assert.deepEqual(exact, {
    truePositive: 9,
    falsePositive: 0,
    falseNegative: 0,
    trueNegative: 72,
    pixelAccuracy: 1,
    iou: 1,
    dice: 1,
  });
  assert.deepEqual(detectComponents(exactMask), [{ xMin: 3, yMin: 3, xMaxExclusive: 6, yMaxExclusive: 6, area: 9 }]);
});

test("threshold errors yield hand-checkable metrics and half-open box bounds", () => {
  const image = makeSyntheticImage();
  const mask = thresholdMask(image, 64);
  const metrics = compareMasks(mask, makeSyntheticGroundTruth());
  assert.equal(metrics.truePositive, 9);
  assert.equal(metrics.falsePositive, 16);
  assert.equal(metrics.falseNegative, 0);
  assert.equal(metrics.trueNegative, 56);
  assert.equal(metrics.pixelAccuracy, 65 / 81);
  assert.equal(metrics.iou, 9 / 25);
  assert.equal(metrics.dice, 18 / 34);
  assert.deepEqual(detectComponents(mask), [{ xMin: 2, yMin: 2, xMaxExclusive: 7, yMaxExclusive: 7, area: 25 }]);
});

test("empty and constant masks use explicit undefined overlap conventions", () => {
  const constantBlack = { width: 2, height: 2, pixels: [0, 0, 0, 0] };
  const noPredictedForeground = thresholdMask(constantBlack, 1);
  const noGroundTruthForeground = { width: 2, height: 2, pixels: [0, 0, 0, 0] };
  const emptyMetrics = compareMasks(noPredictedForeground, noGroundTruthForeground);
  assert.equal(emptyMetrics.pixelAccuracy, 1);
  assert.equal(emptyMetrics.iou, null);
  assert.equal(emptyMetrics.dice, null);
  assert.deepEqual(detectComponents(noPredictedForeground), []);
  assert.equal(compareMasks(thresholdMask(constantBlack, 0), noGroundTruthForeground).iou, 0);
});

test("malformed dimensions and nonfinite, sparse, or out-of-range pixels are rejected", () => {
  assert.throws(() => validateGrayImage({ width: 65, height: 1, pixels: Array(65).fill(0) }));
  assert.throws(() => validateGrayImage({ width: 2, height: 2, pixels: [1, 2, 3] }));
  assert.throws(() => validateGrayImage({ width: 2, height: 2, pixels: [1, 2, Number.NaN, 4] }));
  assert.throws(() => validateGrayImage({ width: 2, height: 2, pixels: [1, 2, 3, 256] }));
  const sparse = Array(4);
  assert.throws(() => validateGrayImage({ width: 2, height: 2, pixels: sparse }));
  assert.throws(() => validateGrayImage({ width: 2, height: 2, pixels: undefined }));
});

test("invalid kernels, strides, masks, and mismatched labels are rejected", () => {
  const image = { width: 3, height: 3, pixels: Array(9).fill(1) };
  assert.throws(() => convolveValid(image, [[1], [1, 1]]));
  assert.throws(() => convolveValid(image, [[1]], { stride: 0 }));
  assert.throws(() => convolveValid(image, [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], { dilation: 3 }));
  assert.throws(() => compareMasks({ width: 1, height: 1, pixels: [2] }, { width: 1, height: 1, pixels: [0] }));
  assert.throws(() => compareMasks({ width: 1, height: 1, pixels: [0] }, { width: 2, height: 1, pixels: [0, 0] }));
});
