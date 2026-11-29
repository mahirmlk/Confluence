/* A narrow, fixed-command worker. It never accepts or evaluates user Python. */
const PYODIDE_VERSION = "0.27.7";
const INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const CORE_WHEEL_URL = "/ml-core/v0.1.7/confluence_ml_core-0.1.7-py3-none-any.whl";
const CORE_WHEEL_SHA256 = "b5706eec87a27efb016fe9e00a0b2f2a91e3f72c04e459be18bfea2539012c23";
const MAX_SAMPLES = 1000;
const MAX_RESOLUTION = 120;
const MAX_KNN_DISTANCE_FEATURE_OPS = 15_000_000;
const PROTOCOL_VERSION = 1;
let runtimePromise;
const loadedPackages = new Set();
const requestSequences = new Map();
const terminalRequests = new Set();
const canceledRequests = new Set();
const queuedRequests = new Set();
const MAX_IN_FLIGHT_REQUESTS = 2;
let runQueue = Promise.resolve();
const TERMINAL_REQUEST_HISTORY = 256;

function sendEvent(requestId, type, payload = {}) {
  if (terminalRequests.has(requestId)) return;
  const sequence = (requestSequences.get(requestId) ?? 0) + 1;
  requestSequences.set(requestId, sequence);
  self.postMessage({ protocol_version: PROTOCOL_VERSION, type, request_id: requestId, sequence, ...payload });
  if (["result", "error", "canceled"].includes(type)) {
    terminalRequests.add(requestId);
    requestSequences.delete(requestId);
    canceledRequests.delete(requestId);
    if (terminalRequests.size > TERMINAL_REQUEST_HISTORY) {
      const oldest = terminalRequests.values().next().value;
      terminalRequests.delete(oldest);
    }
  }
}

function sendProgress(requestId, message) {
  if (!canceledRequests.has(requestId)) sendEvent(requestId, "progress", { message });
}

function validate(request) {
  if (!request || Object.getPrototypeOf(request) !== Object.prototype) {
    throw new Error("The local preview request must be a plain object.");
  }
  const requestKeys = Object.keys(request);
  if (requestKeys.some((key) => !["algorithm", "dataset_name", "hyperparameters", "noise", "n_samples", "resolution"].includes(key))) {
    throw new Error("The local preview request contains unsupported fields.");
  }
  if (request.dataset_name !== "blobs" || !["logistic-regression", "gaussian-nb", "decision-tree", "knn", "random-forest", "kmeans"].includes(request.algorithm)) {
    throw new Error("The local pilot supports logistic regression, Gaussian Naive Bayes, decision trees, KNN, Random Forest, or K-Means with the built-in blobs dataset only.");
  }
  const allowedHyperparameters = request.algorithm === "logistic-regression" ? ["C"]
    : request.algorithm === "gaussian-nb" ? ["var_smoothing"]
      : request.algorithm === "decision-tree" ? ["max_depth"] : request.algorithm === "knn" ? ["n_neighbors"] : request.algorithm === "random-forest" ? ["n_estimators"] : ["n_clusters"];
  if (!request.hyperparameters || Object.getPrototypeOf(request.hyperparameters) !== Object.prototype || Object.keys(request.hyperparameters).some((key) => !allowedHyperparameters.includes(key))) {
    throw new Error(request.algorithm === "logistic-regression"
      ? "The local preview accepts only the logistic-regression C parameter."
      : request.algorithm === "gaussian-nb" ? "The local preview accepts only Gaussian Naive Bayes var_smoothing."
        : request.algorithm === "decision-tree" ? "The local preview accepts only the decision-tree max_depth parameter."
          : request.algorithm === "knn" ? "The local preview accepts only the KNN n_neighbors parameter."
              : request.algorithm === "random-forest" ? "The local preview accepts only the Random Forest n_estimators parameter."
                : "The local preview accepts only the K-Means n_clusters parameter.");
  }
  if (!Number.isInteger(request.n_samples) || request.n_samples < 10 || request.n_samples > MAX_SAMPLES) {
    throw new Error(`Choose between 10 and ${MAX_SAMPLES} samples for this local pilot.`);
  }
  if (!Number.isInteger(request.resolution) || request.resolution < 10 || request.resolution > MAX_RESOLUTION) {
    throw new Error(`Choose a grid resolution between 10 and ${MAX_RESOLUTION}.`);
  }
  if (request.algorithm === "knn" && request.n_samples * request.resolution * request.resolution * 2 > MAX_KNN_DISTANCE_FEATURE_OPS) {
    throw new Error("KNN preview exceeds the local distance-computation budget; reduce samples or grid resolution.");
  }
  if (!Number.isFinite(request.noise) || request.noise < 0 || request.noise > 5) {
    throw new Error("Noise must be between 0 and 5.");
  }
  let hyperparameters;
  if (request.algorithm === "logistic-regression") {
    const c = request.hyperparameters?.C ?? 1;
    if (!Number.isFinite(c) || c <= 0 || c > 10000) {
      throw new Error("Logistic-regression C must be a finite value between 0 and 10,000.");
    }
    hyperparameters = { C: c };
  } else if (request.algorithm === "gaussian-nb") {
    const varSmoothing = request.hyperparameters?.var_smoothing ?? 1e-9;
    if (!Number.isFinite(varSmoothing) || varSmoothing < 0 || varSmoothing > 1) {
      throw new Error("Gaussian Naive Bayes var_smoothing must be between 0 and 1.");
    }
    hyperparameters = { var_smoothing: varSmoothing };
  } else if (request.algorithm === "decision-tree") {
    const maxDepth = request.hyperparameters?.max_depth ?? 5;
    if (!Number.isInteger(maxDepth) || maxDepth < 1 || maxDepth > 20) {
      throw new Error("Decision-tree max_depth must be an integer between 1 and 20.");
    }
    hyperparameters = { max_depth: maxDepth };
  } else if (request.algorithm === "knn") {
    const nNeighbors = request.hyperparameters?.n_neighbors ?? 5;
    if (!Number.isInteger(nNeighbors) || nNeighbors < 1 || nNeighbors > 30 || nNeighbors >= request.n_samples) {
      throw new Error("KNN neighbor count must be an integer from 1 to 30 and lower than the sample count.");
    }
    hyperparameters = { n_neighbors: nNeighbors };
  } else if (request.algorithm === "random-forest") {
    const nEstimators = request.hyperparameters?.n_estimators ?? 100;
    if (!Number.isInteger(nEstimators) || nEstimators < 1 || nEstimators > 100) {
      throw new Error("Random Forest tree count must be an integer between 1 and 100 for this local preview.");
    }
    if (nEstimators * request.resolution * request.resolution > 1_500_000) {
      throw new Error("Random Forest preview exceeds the local prediction budget; reduce tree count or grid resolution.");
    }
    hyperparameters = { n_estimators: nEstimators };
  } else {
    const nClusters = request.hyperparameters?.n_clusters ?? 3;
    if (!Number.isInteger(nClusters) || nClusters < 2 || nClusters > 10 || nClusters >= request.n_samples) {
      throw new Error("K-Means cluster count must be an integer from 2 to 10 and lower than the sample count.");
    }
    hyperparameters = { n_clusters: nClusters };
  }
  return {
    algorithm: request.algorithm,
    dataset_name: "blobs",
    hyperparameters,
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

async function ensurePackages(pyodide, requestId, algorithm) {
  const required = algorithm === "kmeans" ? ["scikit-learn"] : ["scikit-learn", "scikit-image"];
  const missing = required.filter((name) => !loadedPackages.has(name));
  if (!missing.length) return;
  sendProgress(requestId, `Loading required local packages: ${missing.join(", ")}…`);
  await pyodide.loadPackage(missing);
  for (const name of missing) loadedPackages.add(name);
}

async function run(requestId, rawRequest) {
  const request = validate(rawRequest);
  const pyodide = await getRuntime(requestId);
  await ensurePackages(pyodide, requestId, request.algorithm);
  const progress = request.algorithm === "kmeans"
    ? "Standardizing blobs, fitting K-Means and predicting the label grid…"
    : request.algorithm === "gaussian-nb"
      ? "Standardizing blobs and fitting Gaussian Naive Bayes probabilities locally…"
      : request.algorithm === "decision-tree"
        ? "Standardizing blobs and fitting the seeded decision tree locally…"
        : request.algorithm === "random-forest"
          ? "Standardizing blobs and fitting the seeded Random Forest locally…"
      : "Fitting logistic regression and evaluating the probability grid…";
  sendProgress(requestId, progress);
  pyodide.globals.set("confluence_request_json", JSON.stringify(request));

  const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.synthetic import make_blobs_dataset
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid

request = json.loads(confluence_request_json)
X, y = make_blobs_dataset(
    n_samples=request["n_samples"], noise=request["noise"], n_classes=2
)
if request["algorithm"] == "logistic-regression":
    import skimage
    from skimage.measure import find_contours
    from confluence_ml.algorithms.classification import fit_logistic_probability_grid
    from confluence_ml.algorithms.classification import prepare_logistic_visualization_features
    X = prepare_logistic_visualization_features(X)
    scikit_image_version = skimage.__version__
    metadata = {
        "original_features": 2,
        "displayed_dimensions": 2,
        "scaled": True,
        "pca_applied": False,
        "explained_variance_ratio": None,
        "total_variance_explained": None,
        "class_names": ["Class 0", "Class 1"]
    }
elif request["algorithm"] == "gaussian-nb":
    import skimage
    from skimage.measure import find_contours
    from sklearn.preprocessing import StandardScaler
    from confluence_ml.algorithms.classification import fit_gaussian_nb_probability_grid
    X = StandardScaler().fit_transform(X)
    scikit_image_version = skimage.__version__
    metadata = {
        "original_features": 2,
        "displayed_dimensions": 2,
        "scaled": True,
        "pca_applied": False,
        "explained_variance_ratio": None,
        "total_variance_explained": None,
        "class_names": ["Class 0", "Class 1"]
    }
elif request["algorithm"] == "decision-tree":
    import skimage
    from skimage.measure import find_contours
    from sklearn.preprocessing import StandardScaler
    from confluence_ml.algorithms.classification import fit_decision_tree_probability_grid
    X = StandardScaler().fit_transform(X)
    scikit_image_version = skimage.__version__
    metadata = {
        "original_features": 2,
        "displayed_dimensions": 2,
        "scaled": True,
        "pca_applied": False,
        "explained_variance_ratio": None,
        "total_variance_explained": None,
        "class_names": ["Class 0", "Class 1"]
    }
elif request["algorithm"] == "random-forest":
    import skimage
    from skimage.measure import find_contours
    from sklearn.preprocessing import StandardScaler
    from confluence_ml.algorithms.classification import fit_random_forest_probability_grid
    X = StandardScaler().fit_transform(X)
    scikit_image_version = skimage.__version__
    metadata = {
        "original_features": 2,
        "displayed_dimensions": 2,
        "scaled": True,
        "pca_applied": False,
        "explained_variance_ratio": None,
        "total_variance_explained": None,
        "class_names": ["Class 0", "Class 1"]
    }
elif request["algorithm"] == "knn":
    import skimage
    from skimage.measure import find_contours
    from sklearn.preprocessing import StandardScaler
    from confluence_ml.algorithms.classification import fit_knn_probability_grid
    X = StandardScaler().fit_transform(X)
    scikit_image_version = skimage.__version__
    metadata = {
        "original_features": 2, "displayed_dimensions": 2, "scaled": True,
        "pca_applied": False, "explained_variance_ratio": None,
        "total_variance_explained": None, "class_names": ["Class 0", "Class 1"]
    }
elif request["algorithm"] == "kmeans":
    from sklearn.preprocessing import StandardScaler
    from confluence_ml.algorithms.kmeans import fit_kmeans_visualization
    # VisualizationPipeline always standardizes before its 2D branch. K-Means
    # has no second algorithm-specific scale step in this API path.
    X = StandardScaler().fit_transform(X)
    scikit_image_version = None
    metadata = {
        "original_features": 2,
        "displayed_dimensions": 2,
        "scaled": True,
        "pca_applied": False,
        "explained_variance_ratio": None,
        "total_variance_explained": None,
        "class_names": ["Class 0", "Class 1"]
    }
x_min, x_max, y_min, y_max = compute_grid_bounds(X)
xx, yy = generate_meshgrid(
    (x_min, x_max), (y_min, y_max), request["resolution"]
)
if request["algorithm"] == "logistic-regression":
    grid, model = fit_logistic_probability_grid(
        request["hyperparameters"], X, y, xx, yy
    )
    contours = find_contours(grid, level=0.5)
    result = {
        "grid": grid.tolist(),
        "contour_lines": [contour.tolist() for contour in contours],
        "points": {"X": X.tolist(), "y": y.astype(float).tolist()},
        "algorithm": request["algorithm"],
        "cache_hit": False,
        "grid_bounds": {
            "x_min": float(x_min), "x_max": float(x_max),
            "y_min": float(y_min), "y_max": float(y_max)
        },
        "viz_metadata": metadata
    }
elif request["algorithm"] == "gaussian-nb":
    grid, model = fit_gaussian_nb_probability_grid(
        request["hyperparameters"], X, y, xx, yy
    )
    contours = find_contours(grid, level=0.5)
    result = {
        "grid": grid.tolist(),
        "contour_lines": [contour.tolist() for contour in contours],
        "points": {"X": X.tolist(), "y": y.astype(float).tolist()},
        "algorithm": request["algorithm"],
        "cache_hit": False,
        "grid_bounds": {
            "x_min": float(x_min), "x_max": float(x_max),
            "y_min": float(y_min), "y_max": float(y_max)
        },
        "viz_metadata": metadata
    }
elif request["algorithm"] == "decision-tree":
    grid, model = fit_decision_tree_probability_grid(
        request["hyperparameters"], X, y, xx, yy
    )
    contours = find_contours(grid, level=0.5)
    result = {
        "grid": grid.tolist(),
        "contour_lines": [contour.tolist() for contour in contours],
        "points": {"X": X.tolist(), "y": y.astype(float).tolist()},
        "algorithm": request["algorithm"],
        "cache_hit": False,
        "grid_bounds": {
            "x_min": float(x_min), "x_max": float(x_max),
            "y_min": float(y_min), "y_max": float(y_max)
        },
        "viz_metadata": metadata
    }
elif request["algorithm"] == "knn":
    grid, model = fit_knn_probability_grid(
        request["hyperparameters"], X, y, xx, yy
    )
    contours = find_contours(grid, level=0.5)
    result = {
        "grid": grid.tolist(),
        "contour_lines": [contour.tolist() for contour in contours],
        "points": {"X": X.tolist(), "y": y.astype(float).tolist()},
        "algorithm": request["algorithm"], "cache_hit": False,
        "grid_bounds": {"x_min": float(x_min), "x_max": float(x_max), "y_min": float(y_min), "y_max": float(y_max)},
        "viz_metadata": metadata
    }
elif request["algorithm"] == "random-forest":
    grid, model = fit_random_forest_probability_grid(
        request["hyperparameters"], X, y, xx, yy
    )
    contours = find_contours(grid, level=0.5)
    result = {
        "grid": grid.tolist(),
        "contour_lines": [contour.tolist() for contour in contours],
        "points": {"X": X.tolist(), "y": y.astype(float).tolist()},
        "algorithm": request["algorithm"], "cache_hit": False,
        "grid_bounds": {"x_min": float(x_min), "x_max": float(x_max), "y_min": float(y_min), "y_max": float(y_max)},
        "viz_metadata": metadata
    }
else:
    label_grid, metrics = fit_kmeans_visualization(
        X, xx, yy, request["hyperparameters"]["n_clusters"]
    )
    result = {
        "label_grid": label_grid.tolist(),
        "points": {"X": X.tolist(), "y": y.astype(float).tolist()},
        "algorithm": request["algorithm"],
        "metrics": metrics,
        "cache_hit": False,
        "grid_bounds": {
            "x_min": float(x_min), "x_max": float(x_max),
            "y_min": float(y_min), "y_max": float(y_max)
        },
        "viz_metadata": metadata
    }
json.dumps({
    "result": result,
    "provenance": {
        "engine": "Pyodide Web Worker",
        "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0],
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "scikit_image_version": scikit_image_version,
        "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
  pyodide.globals.delete("confluence_request_json");
  const output = JSON.parse(resultJson);
  if (canceledRequests.has(requestId)) return;
  sendEvent(requestId, "result", {
    result: output.result,
    provenance: output.provenance,
  });
}

self.onmessage = async (event) => {
  const { protocol_version: protocolVersion, type, request_id: requestId, sequence, request } = event.data || {};
  if (!Number.isInteger(requestId) || requestId < 1) return;
  if (protocolVersion !== PROTOCOL_VERSION) {
    sendEvent(requestId, "error", { message: `Unsupported local worker protocol version: ${String(protocolVersion)}.` });
    return;
  }
  if (!Number.isInteger(sequence) || sequence !== 0) {
    sendEvent(requestId, "error", { message: "The local worker request sequence must start at 0." });
    return;
  }
  if (type === "cancel") {
    if (terminalRequests.has(requestId)) return;
    canceledRequests.add(requestId);
    sendEvent(requestId, "canceled");
    return;
  }
  if (type !== "run" || terminalRequests.has(requestId) || queuedRequests.has(requestId) || requestSequences.has(requestId)) return;
  if (queuedRequests.size >= MAX_IN_FLIGHT_REQUESTS) {
    sendEvent(requestId, "error", { message: "The local worker is at its bounded in-flight request limit." });
    return;
  }

  // Pyodide exposes one mutable Python global namespace and isn't safe to run
  // independent experiments concurrently. Keep a small FIFO so each request
  // owns its globals until the corresponding result has been serialized.
  queuedRequests.add(requestId);
  const currentRun = runQueue.then(async () => {
    try {
      if (terminalRequests.has(requestId)) return;
      await run(requestId, request);
    } catch (error) {
      sendEvent(requestId, "error", {
        message: error instanceof Error ? error.message : String(error),
      });
    } finally {
      queuedRequests.delete(requestId);
    }
  });
  runQueue = currentRun.catch(() => {});
  await currentRun;
};
