# P5 Computer Vision Lab first slice

## Scope and requirement progress

This branch implements a small, deterministic image-processing lesson for a fixed 9×9 grayscale fixture. It is a partial CV-01 slice, not a trained computer-vision model.

| Requirement | Progress | Evidence | Remaining work |
| --- | --- | --- | --- |
| CV-01: image preprocessing and convolution | In progress | Generated grayscale pixel grid; selectable 3×3 Sobel-x, Sobel-y, box-blur and identity kernels; computed signed correlation map, ReLU map, stride, valid-padding shape and 2×2 max pool. | User image decode/resize/crop/normalization, color channels, augmentation and PyTorch numerical parity. |
| CV-01: segmentation/detection | In progress | Threshold operation computes a binary mask; TP/FP/FN/TN, pixel accuracy, IoU and Dice compare it to the declared ground-truth mask; 4-connected components return measured half-open bounding boxes and pixel areas. | CNN classifier, confidence thresholding on a trained detector, IoU matching, precision/recall/mAP, semantic class masks. |
| VIS-02/03: truthful, linked visualization | In progress | Every grid is generated from current computation with exact accessible cell values; selecting a response highlights the input patch and shows its dot product; playback advances the selected kernel position and pauses for hidden tabs; reduced-motion users get manual stepping. | Browser visual, keyboard, screen-reader, mobile and reduced-motion review. |
| Numerical checks | In progress | Hand-computed correlation, stride/dilation shape, ReLU/pooling, perfect and imperfect segmentation metrics, boxes, empty-mask convention, malformed image rejection. | Cross-check against an independent library reference and broader random fixtures. |

## Scientific conventions

- Input is generated entirely in code: 9×9 pixels, background value 12, 5×5 halo value 96, center 3×3 object value 210. The labeled target is exactly that bright center square. Pixel values are grayscale intensities in `[0,255]`; no image is uploaded, fetched, or persisted.
- The spatial operation applies the displayed kernel without a 180° flip. The UI calls this **2D correlation**, even though many machine-learning libraries use “convolution” for the same learned-filter operation.
- Valid padding adds no border pixels. For input width `W`, kernel width `K`, dilation `D`, and stride `S`, output width is `floor((W - ((K - 1)D + 1)) / S) + 1`. The initial lesson uses 3×3 kernels and dilation 1; the core also validates and computes bounded dilation.
- ReLU applies `max(0, x)`. Max pooling is a non-overlapping 2×2 reduction by maximum in this UI.
- Threshold segmentation uses `pixel >= threshold`. IoU is `TP/(TP+FP+FN)`; Dice is `2TP/(2TP+FP+FN)`. If the corresponding union/denominator is empty, the metric is `null` and the UI states that it is undefined instead of assigning a score.
- Connected components use 4-neighbor connectivity. Bounding-box minima are inclusive and maxima exclusive; component “area” is the exact foreground-pixel count, not the box area.
- Heatmap colors encode sign and relative magnitude within that displayed map. Exact numbers remain visible in the cells, and all cells have accessible row/column/value labels.

## Validation

From `frontend/`:

```text
npm run test:vision
exit 0 — 8 passed, 0 failed (Node v24.13.0, experimental TypeScript stripping)

strict TypeScript check of src/lib/vision/image-ops.ts
exit 0 — core math module only

git diff --check
exit 0
```

The test emits Node's `MODULE_TYPELESS_PACKAGE_JSON` warning when importing a `.ts` core module in this CommonJS-style package. No package module mode was changed. The isolated worktree has no `node_modules`, so full frontend typechecking and the Next production build are unverified; the strict check covered only the pure TypeScript math module. Browser rendering, screen-reader use and mobile behavior were also not verified.

## Explicit deferrals

No user upload, camera, EXIF parsing, pretrained weights, CNN training, class-probability output, Grad-CAM, integrated gradients, object detector, segmentation model or ViT is included. The measured threshold mask and connected-component boxes are deterministic image-processing outputs, not ML predictions or confidence estimates.
