/* A narrow, fixed-command worker. It never accepts or evaluates user Python. */
const PYODIDE_VERSION = "0.27.7";
const INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const CORE_WHEEL_URL = "/ml-core/v0.1.1/confluence_ml_core-0.1.1-py3-none-any.whl";
const CORE_WHEEL_SHA256 = "2302bdb816b8f489c661b42e82a3db8540a4b42f986da1003b9a543224558b03";
const MAX_SAMPLES = 1000;
const MAX_RESOLUTION = 120;
let runtimePromise;

function sendProgress(requestId, message) {
  self.postMessage({ type: "progress", request_id: requestId, message });
}

function validate(request) {
  if (!request || Object.getPrototypeOf(request) !== Object.prototype) {
    throw new Error("The local preview request must be a plain object.");
  }
  const requestKeys = Object.keys(request);
  if (requestKeys.some((key) => !["algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "resolution"].includes(key))) {
    throw new Error("The local preview request contains unsupported fields.");
  }
  if (request.algorithm !== "logistic-regression" || request.dataset_name !== "blobs") {
    throw new Error("The local pilot supports logistic regression with the built-in blobs dataset only.");
  }
  if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype || Object.keys(request.hyperparameters).some((key) => key !== "C")) {
    throw new Error("The local preview accepts only the logistic-regression C parameter.");
  }
  if (!Number.isInteger(request.n_samples) || request.n_samples < 10 || request.n_samples > MAX_SAMPLES) {
    throw new Error(`Choose between 10 and ${MAX_SAMPLES} samples for this local pilot.`);
  }
  if (!Number.isInteger(request.resolution) || request.resolution < 10 || request.resolution > MAX_RESOLUTION) {
    throw new Error(`Choose a grid resolution between 10 and ${MAX_RESOLUTION}.`);
  }
  if (!Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) {
    throw new Error("Noise must be between 0 and 5.");
  }
  const c = request.hyperparameters?.C ?? 1;
  if (!Number.isFinite(c) || c <= 0 || c > 10000) {
    throw new Error("Logistic-regression C must be a finite value between 0 and 10,000.");
  }
  return {
    algorithm: "logistic-regression",
    dataset_name: "blobs",
    hyperparameters: { C: c },
    noise: request.noise,
    n_samples: request.n_samples,
    resolution: request.resolution,
  };
}

async function readBoundedResponse(response, limit) {
  const declaredLength = Number(response.headers.get("content-length"));
  if (Number.isFinite(declaredLength) && declaredLength > limit) {
    throw new Error("The local scientific package exceeded its size limit.");
  }
  if (!response.body) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (bytes.byteLength > limit) throw new Error("The local scientific package exceeded its size limit.");
    return bytes;
  }
  const reader = response.body.getReader();
  const chunks = [];
  let size = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > limit) {
      await reader.cancel();
      throw new Error("The local scientific package exceeded its size limit.");
    }
    chunks.push(value);
  }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

async function getRuntime(requestId) {
  if (!runtimePromise) {
    runtimePromise = (async () => {
      sendProgress(requestId, "Loading pinned Pyodide runtime assets from jsDelivr…");
      importScripts(`${INDEX_URL}pyodide.js`);
      const pyodide = await self.loadPyodide({ indexURL: INDEX_URL });

      sendProgress(requestId, "Loading NumPy, scikit-learn, SciPy, and scikit-image…");
      await pyodide.loadPackage(["scikit-learn", "scikit-image"]);

      sendProgress(requestId, "Verifying and loading Confluence’s local scientific package…");
      const wheelResponse = await fetch(CORE_WHEEL_URL, { credentials: "same-origin", cache: "force-cache" });
      if (!wheelResponse.ok) throw new Error("The local scientific package could not be loaded.");
      const wheelBytes = await readBoundedResponse(wheelResponse, 65536);
      const wheelDigest = Array.from(new Uint8Array(await self.crypto.subtle.digest("SHA-256", wheelBytes)))
        .map((byte) => byte.toString(16).padStart(2, "0")).join("");
      if (wheelDigest !== CORE_WHEEL_SHA256) throw new Error("The local scientific package checksum did not match the reviewed version.");
      pyodide.FS.writeFile("/confluence_ml_core.whl", wheelBytes);
      pyodide.globals.set("confluence_wheel_path", "/confluence_ml_core.whl");
      await pyodide.runPythonAsync(
        "import sys\nsys.path.insert(0, confluence_wheel_path)\n"
      );
      pyodide.globals.delete("confluence_wheel_path");
      return pyodide;
    })().catch((error) => {
      runtimePromise = undefined;
      throw error;
    });
  }
  return runtimePromise;
}

async function run(requestId, rawRequest) {
  const request = validate(rawRequest);
  const pyodide = await getRuntime(requestId);
  sendProgress(requestId, "Fitting logistic regression and evaluating the probability grid…");
  pyodide.globals.set("confluence_request_json", JSON.stringify(request));

  const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
import skimage
from skimage.measure import find_contours
from confluence_ml.algorithms.classification import fit_logistic_probability_grid
from confluence_ml.algorithms.classification import prepare_logistic_visualization_features
from confluence_ml.datasets.synthetic import make_blobs_dataset
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid

request = json.loads(confluence_request_json)
X, y = make_blobs_dataset(
    n_samples=request["n_samples"], noise=request["noise"], n_classes=2
)
X = prepare_logistic_visualization_features(X)
x_min, x_max, y_min, y_max = compute_grid_bounds(X)
xx, yy = generate_meshgrid(
    (x_min, x_max), (y_min, y_max), request["resolution"]
)
grid, model = fit_logistic_probability_grid(
    request["hyperparameters"], X, y, xx, yy
)
contours = find_contours(grid, level=0.5)
json.dumps({
    "grid": grid.tolist(),
    "contour_lines": [contour.tolist() for contour in contours],
    "points": {"X": X.tolist(), "y": y.astype(float).tolist()},
    "algorithm": request["algorithm"],
    "cache_hit": False,
    "grid_bounds": {
        "x_min": float(x_min), "x_max": float(x_max),
        "y_min": float(y_min), "y_max": float(y_max)
    },
    "viz_metadata": {
        "original_features": 2,
        "displayed_dimensions": 2,
        "scaled": True,
        "pca_applied": False,
        "explained_variance_ratio": None,
        "total_variance_explained": None,
        "class_names": ["Class 0", "Class 1"]
    },
    "provenance": {
        "engine": "Pyodide Web Worker",
        "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0],
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "scikit_image_version": skimage.__version__,
        "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
  pyodide.globals.delete("confluence_request_json");
  const output = JSON.parse(resultJson);
  self.postMessage({
    type: "result",
    request_id: requestId,
    result: {
      grid: output.grid,
      contour_lines: output.contour_lines,
      points: output.points,
      algorithm: output.algorithm,
      cache_hit: output.cache_hit,
      grid_bounds: output.grid_bounds,
      viz_metadata: output.viz_metadata,
    },
    provenance: output.provenance,
  });
}

self.onmessage = async (event) => {
  const { type, request_id: requestId, request } = event.data || {};
  if (type !== "run" || !Number.isInteger(requestId)) return;
  try {
    await run(requestId, request);
  } catch (error) {
    self.postMessage({
      type: "error",
      request_id: requestId,
      message: error instanceof Error ? error.message : String(error),
    });
  }
};
