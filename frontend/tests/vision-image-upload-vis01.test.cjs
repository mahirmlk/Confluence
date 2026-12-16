const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("vision image upload subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/vision/ImageUploadSection.tsx");

  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(LUMA_TEX/u);
  assert.match(component, /katex\.renderToString\(MINMAX_TEX/u);
  assert.match(component, /role="math"/u);

  assert.match(component, /Predict before you preprocess/u);
  assert.match(component, /Output mean will be/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualBand/u);
  assert.match(component, /prediction === actualBand/u);
  assert.match(component, /\}, \[sourceIdentity, targetSize, fit, normalization, augmentation\]/u);

  assert.match(component, /Validate signature/u);
  assert.match(component, /Decode pixels only/u);
  assert.match(component, /Preprocess deterministically/u);

  assert.match(component, /Derivation \(expandable\): why validation and re-encoding strip metadata/u);
  assert.match(component, /never reads GPS, camera/u);
  assert.match(component, /constant resized image maps to all zeros/u);

  assert.match(component, /aria-pressed=\{activePanel === panel\}/u);
  assert.match(component, /activePanel !== null && activePanel !== "source" \? \{ opacity: 0\.15 \}/u);
  assert.match(component, /activePanel !== null && activePanel !== "processed" \? \{ opacity: 0\.15 \}/u);
  assert.match(component, /activePanel !== null && activePanel !== "metadata" \? \{ opacity: 0\.15 \}/u);

  assert.match(component, /Export processed SVG/u);
  assert.match(component, /uploaded-image-preprocessed\.svg/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /image-preprocess-recompute\.py/u);
  assert.match(component, /#cnn-title/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 16 Dec 2026/u);
  assert.match(component, /no\s+classification, face recognition, sensitive-attribute inference, OCR, or location extraction/u);
  assert.doesNotMatch(component, /fetch\(/u, "image upload section stays local without network calls");
  assert.doesNotMatch(component, /localStorage|sessionStorage/u, "uploaded pixels and metadata are not persisted by this section");
});

test("image upload validates bytes before decode, strips metadata by canvas re-encode, and mounts before CNN", () => {
  const component = read("frontend/src/app/labs/vision/ImageUploadSection.tsx");
  const core = read("packages/vision-core/src/image-upload-core.ts");
  const lab = read("frontend/src/app/labs/vision/VisionLab.tsx");

  assert.match(component, /disabled=\{!consent \|\| processing\}/u);
  assert.match(component, /I consent to process the selected image locally/u);
  assert.match(component, /accept="\.png,\.jpg,\.jpeg,\.webp,image\/png,image\/jpeg,image\/webp"/u);
  assert.match(component, /inspectImageBytes\(bytes, file\.type\)/u);
  assert.ok(component.indexOf("inspectImageBytes(bytes, file.type)") < component.indexOf("decodeImage(file)"), "magic-byte inspection happens before browser decoding");
  assert.match(component, /createImageBitmap\(blob, \{ imageOrientation: "from-image" \}/u);
  assert.match(component, /canvas\.toBlob/u);
  assert.match(component, /Sanitized preview re-encoded from decoded image pixels/u);
  assert.match(component, /URL\.revokeObjectURL/u);
  assert.match(component, /Remove image/u);
  assert.match(component, /crypto\.subtle\.digest\(\s*"SHA-256"/u);

  assert.match(core, /MAX_UPLOAD_BYTES = 2 \* 1024 \* 1024/u);
  assert.match(core, /MAX_UPLOAD_EDGE = 2048/u);
  assert.match(core, /JPEG APP1 EXIF segment/u);
  assert.match(core, /PNG eXIf chunk/u);
  assert.match(core, /WebP EXIF chunk/u);
  assert.match(core, /SVG and script-bearing files are rejected/u);
  assert.match(core, /rgbaToGrayscale/u);
  assert.match(core, /centerCropSquare/u);
  assert.match(core, /resizeNearest/u);
  assert.match(core, /normalizeGrayscale/u);

  const uploadIndex = lab.indexOf("<ImageUploadSection />");
  const cnnIndex = lab.indexOf("<CnnSection />");
  const segmentationIndex = lab.indexOf('id="segmentation-title"');
  assert.ok(segmentationIndex > -1 && uploadIndex > segmentationIndex && cnnIndex > uploadIndex, "upload preprocessing mounts after the classical pipeline and before learned CNN");
  assert.match(lab, /re-encodes the preview from decoded pixels so EXIF\/XMP\/ICC\/text metadata is stripped/u);
  assert.match(lab, /No pretrained model inference on uploaded photos is implied/u);
});
