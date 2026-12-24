/* A narrow, fixed-command worker. It never accepts or evaluates user Python. */
const PYODIDE_VERSION = "0.27.7";
const INDEX_URL = new URL(`/pyodide/v${PYODIDE_VERSION}/full/`, self.location.origin).href;
const UPSTREAM_INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const CORE_WHEEL_URL = "/ml-core/v0.1.79/confluence_ml_core-0.1.79-py3-none-any.whl";
const CORE_WHEEL_SHA256 = "522c4948b27199bfcdf3b7d374f6e292373fd016afeebd3bff3040bb20813c4c";
const MAX_CORE_WHEEL_BYTES = 128 * 1024;
importScripts("/workers/classical-ml-workspace-validator.js");
const validate = self.ConfluenceClassicalMlValidator.validate;
const isBuiltinClassificationDataset = self.ConfluenceClassicalMlValidator.isBuiltinClassificationDataset;
const EVENT_SCHEMA_VERSION = 1;
const PROTOCOL_VERSION = 3;
let runtimePromise;
let warmPromise;
const loadedPackages = new Set();
const requestSequences = new Map();
const requestContexts = new Map();
const terminalRequests = new Set();
const canceledRequests = new Set();
const queuedRequests = new Set();
const requestStartedAt = new Map();
const MAX_IN_FLIGHT_REQUESTS = 2;
let runQueue = Promise.resolve();
const TERMINAL_REQUEST_HISTORY = 256;

function sendEvent(requestId, type, payload = {}) {
  if (terminalRequests.has(requestId)) return;
  const sequence = (requestSequences.get(requestId) ?? 0) + 1;
  requestSequences.set(requestId, sequence);
  let eventPayload = payload;
  if (type === "result" && typeof payload.provenance === "object" && payload.provenance !== null) {
    const startedAt = requestStartedAt.get(requestId);
    if (Number.isFinite(startedAt)) {
      eventPayload = {
        ...payload,
        provenance: { ...payload.provenance, worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)) },
      };
    }
  }
  const context = requestContexts.get(requestId) || {
    run_id: `worker-run-${requestId}`,
    attempt_id: `worker-attempt-${requestId}`,
  };
  self.postMessage({
    schema_version: EVENT_SCHEMA_VERSION,
    protocol_version: PROTOCOL_VERSION,
    ...context,
    request_id: requestId,
    sequence,
    timestamp: new Date().toISOString(),
    source: "Pyodide Web Worker",
    type,
    ...eventPayload,
  });
  if (["result", "error", "canceled"].includes(type)) {
    terminalRequests.add(requestId);
    requestSequences.delete(requestId);
    requestContexts.delete(requestId);
    canceledRequests.delete(requestId);
    requestStartedAt.delete(requestId);
    if (terminalRequests.size > TERMINAL_REQUEST_HISTORY) {
      const oldest = terminalRequests.values().next().value;
      terminalRequests.delete(oldest);
    }
  }
}

function sendProgress(requestId, message) {
  if (!canceledRequests.has(requestId)) sendEvent(requestId, "progress", { message });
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
      sendProgress(requestId, "Loading pinned Pyodide runtime assets from the versioned local cache…");
      let pyodide;
      try {
        importScripts(`${INDEX_URL}pyodide.js`);
        pyodide = await self.loadPyodide({ indexURL: INDEX_URL });
      } catch {
        sendProgress(requestId, "Local runtime assets are unavailable; trying the pinned upstream assets…");
        importScripts(`${UPSTREAM_INDEX_URL}pyodide.js`);
        pyodide = await self.loadPyodide({ indexURL: UPSTREAM_INDEX_URL });
      }

      sendProgress(requestId, "Verifying and loading Confluence’s local scientific package…");
      let wheelResponse = await fetch(CORE_WHEEL_URL, { credentials: "same-origin", cache: "force-cache" }).catch(() => null);
      if (!wheelResponse?.ok) {
        // A cached failure (HTTP cache or offline cache from an earlier
        // outage) must not brick every later run: retry bypassing caches.
        sendProgress(requestId, "Retrying the local scientific package load bypassing cached copies…");
        wheelResponse = await fetch(CORE_WHEEL_URL, { credentials: "same-origin", cache: "reload" }).catch(() => null);
      }
      if (!wheelResponse?.ok) {
        throw new Error(`The local scientific package could not be loaded (HTTP ${wheelResponse?.status ?? "network error"} from ${CORE_WHEEL_URL}).`);
      }
      const wheelBytes = await readBoundedResponse(wheelResponse, MAX_CORE_WHEEL_BYTES);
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
  const required = ["kmeans", "clustering", "clustering-elbow", "decision-path", "prediction-explanation", "autopsy", "training-errors", "training-playground", "algorithm-race", "benchmark-suite", "hyperparameter-comparison", "dataset-generator-preview", "recommendations", "permutation", "counterfactual", "multiclass-counterfactual", "partial-dependence", "multiclass-partial-dependence", "imbalance", "hyperparameter-search", "hyperparameter-grid-search", "bias-variance", "anomaly", "active-learning", "shapley", "multiclass-shapley", "fitted-calibration", "multiclass-temperature-calibration", "calibration", "fairness", "robustness", "pipeline", "uploaded-pipeline", "regression", "dim-reduction", "pca-explore"].includes(algorithm) ? ["scikit-learn"] : ["scikit-learn", "scikit-image"];
  const missing = required.filter((name) => !loadedPackages.has(name));
  if (!missing.length) return;
  sendProgress(requestId, `Loading required local packages: ${missing.join(", ")}…`);
  await pyodide.loadPackage(missing);
  for (const name of missing) loadedPackages.add(name);
}

async function run(requestId, rawRequest) {
  const request = validate(rawRequest);
  const pyodide = await getRuntime(requestId);
  await ensurePackages(pyodide, requestId, ["autopsy", "training-errors", "training-playground", "algorithm-race", "benchmark-suite", "hyperparameter-comparison", "dataset-generator-preview", "recommendations", "uploaded-autopsy", "permutation", "counterfactual", "multiclass-counterfactual", "partial-dependence", "multiclass-partial-dependence", "imbalance", "hyperparameter-search", "hyperparameter-grid-search", "bias-variance", "anomaly", "active-learning", "shapley", "multiclass-shapley", "fitted-calibration", "multiclass-temperature-calibration", "uploaded-permutation", "calibration", "uploaded-calibration", "uploaded-multiclass-temperature-calibration", "uploaded-multiclass-shapley", "uploaded-multiclass-partial-dependence", "uploaded-multiclass-counterfactual", "fairness", "uploaded-fairness", "robustness", "uploaded-robustness", "pipeline", "uploaded-pipeline", "uploaded-classification", "dim-reduction", "pca-explore", "clustering", "clustering-elbow", "decision-path", "prediction-explanation", "classification-metrics", "classification-learning-curve", "classification-cross-validation", "classification-coefficients"].includes(request.operation) ? (["uploaded-autopsy", "classification-metrics", "classification-learning-curve", "classification-coefficients"].includes(request.operation) ? "autopsy" : request.operation === "uploaded-permutation" ? "permutation" : request.operation === "uploaded-calibration" ? "calibration" : request.operation === "uploaded-multiclass-temperature-calibration" ? "multiclass-temperature-calibration" : request.operation === "uploaded-multiclass-shapley" ? "multiclass-shapley" : request.operation === "uploaded-multiclass-partial-dependence" ? "multiclass-partial-dependence" : request.operation === "uploaded-multiclass-counterfactual" ? "multiclass-counterfactual" : request.operation === "uploaded-fairness" ? "fairness" : request.operation === "uploaded-robustness" ? "robustness" : request.operation === "uploaded-pipeline" ? "pipeline" : request.operation) : ["regression", "regression-metrics", "regression-learning-curve", "regression-cross-validation"].includes(request.operation) ? "regression" : request.algorithm);
  if (request.operation === "dataset-generator-preview") {
    sendProgress(requestId, `Generating ${request.n_samples} seeded ${request.generator} samples in the local worker…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import make_interactive_dataset

request = json.loads(confluence_request_json)
X, y = make_interactive_dataset(request["generator"], request["n_samples"], request["noise"], request["n_classes"])
json.dumps({
    "result": {"X": X.tolist(), "y": y.astype(int).tolist(), "generator": request["generator"], "n_samples": len(X), "n_classes": int(len(np.unique(y)))},
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
    pyodide.globals.delete("confluence_request_json");
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", JSON.parse(resultJson));
    return;
  }
  if (request.operation === "recommendations") {
    sendProgress(requestId, "Measuring the seeded dataset shape and applying transparent local baseline rules…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.recommendations import recommend_algorithms

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
class_counts = np.bincount(y.astype(int)).astype(int).tolist()
json.dumps({
    "result": {"recommendations": recommend_algorithms(request["dataset_name"], len(X), X.shape[1], class_counts)},
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
    pyodide.globals.delete("confluence_request_json");
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", JSON.parse(resultJson));
    return;
  }
  if (request.operation === "training-errors") {
    sendProgress(requestId, "Generating the seeded dataset and inspecting in-sample training mistakes locally…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.training_errors import build_training_error_autopsy

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = build_training_error_autopsy(
    request["algorithm"], X, y, ["Feature 1", "Feature 2"], request["hyperparameters"],
    max_cases=20, neighbor_count=3,
)
json.dumps({
    "result": result,
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0],
        "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__,
        "seed": 42, "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
    pyodide.globals.delete("confluence_request_json");
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", JSON.parse(resultJson));
    return;
  }
  if (request.operation === "training-playground") {
    sendProgress(requestId, `Generating the selected seeded dataset and computing ${request.algorithm} model states locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.training_playground import build_training_playground_frames

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
frames = build_training_playground_frames(request["algorithm"], X, y, request["hyperparameters"], request["resolution"])
json.dumps({
    "result": {"frames": frames, "resolution": request["resolution"], "seed": 42},
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
    pyodide.globals.delete("confluence_request_json");
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", JSON.parse(resultJson));
    return;
  }
  if (request.operation === "hyperparameter-comparison") {
    sendProgress(requestId, `Fitting four ${request.algorithm} presets against one seeded stratified holdout locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import run_hyperparameter_comparison

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = run_hyperparameter_comparison(X, y, request["algorithm"], request["configs"], request["resolution"])
result.update({"dataset_name": request["dataset_name"], "n_samples": len(X), "resolution": request["resolution"], "seed": 42})
json.dumps({
    "result": result,
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
    pyodide.globals.delete("confluence_request_json");
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", JSON.parse(resultJson));
    return;
  }
  if (request.operation === "algorithm-race") {
    sendProgress(requestId, `Splitting seeded ${request.dataset_name} data and fitting the selected holdout models locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import iter_classification_race_from_data

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
results = list(iter_classification_race_from_data(X, y, request["algorithms"], request["resolution"]))
json.dumps({
    "result": {"results": results, "dataset_name": request["dataset_name"], "n_samples": request["n_samples"], "resolution": request["resolution"], "seed": 42},
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
    pyodide.globals.delete("confluence_request_json");
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", JSON.parse(resultJson));
    return;
  }
  if (request.operation === "benchmark-suite") {
    sendProgress(requestId, `Running ${request.algorithms.length} bounded classifiers across ${request.datasets.length} bundled datasets in the local worker…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import run_classification_benchmark

request = json.loads(confluence_request_json)
results = []
for dataset_name in request["datasets"]:
    X, y = generate_builtin_dataset(dataset_name, n_samples=request["n_samples"], noise=request["noise"])
    for result in run_classification_benchmark(X, y, request["algorithms"]):
        result["dataset"] = dataset_name
        results.append(result)
json.dumps({
    "result": {"results": results, "datasets": request["datasets"], "n_samples": request["n_samples"], "seed": 42},
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"
    }
})
`);
    pyodide.globals.delete("confluence_request_json");
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", JSON.parse(resultJson));
    return;
  }
  if (request.operation === "clustering") {
    sendProgress(requestId, `Generating ${request.dataset_name} and fitting ${request.algorithm} in the same standardized feature space as the retained API…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid
from confluence_ml.algorithms.clustering import fit_and_predict_clustering, prepare_clustering_visualization_features

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
X, metadata = prepare_clustering_visualization_features(X)
bounds = compute_grid_bounds(X)
xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), request["resolution"])
label_grid, metrics = fit_and_predict_clustering(request["algorithm"], request["hyperparameters"], X, xx, yy)
json.dumps({
    "result": {
        "label_grid": label_grid.tolist(), "points": {"X": X.tolist(), "y": y.astype(int).tolist()},
        "algorithm": request["algorithm"], "metrics": metrics, "cache_hit": False,
        "grid_bounds": {"x_min": float(bounds[0]), "x_max": float(bounds[1]), "y_min": float(bounds[2]), "y_max": float(bounds[3])},
        "viz_metadata": metadata
    },
    "provenance": {"engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"}
})
`);
    pyodide.globals.delete("confluence_request_json");
    const output = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", output);
    return;
  }
  if (request.operation === "clustering-elbow") {
    sendProgress(requestId, "Generating the selected dataset and computing the bounded K-Means elbow and silhouette series locally…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.clustering import compute_clustering_elbow

request = json.loads(confluence_request_json)
X, _ = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = compute_clustering_elbow(X, request["k_min"], request["k_max"])
json.dumps({
    "result": result,
    "provenance": {"engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"}
})
`);
    pyodide.globals.delete("confluence_request_json");
    const output = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", output);
    return;
  }
  if (request.operation === "decision-path") {
    sendProgress(requestId, `Fitting ${request.algorithm} on the selected seeded dataset and tracing the query point locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.metrics import compute_decision_path_from_data

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = compute_decision_path_from_data(request["algorithm"], request["hyperparameters"], X, y, request["point"])
json.dumps({
    "result": result,
    "provenance": {"engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"}
})
`);
    pyodide.globals.delete("confluence_request_json");
    const output = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", output);
    return;
  }
  if (request.operation === "prediction-explanation") {
    sendProgress(requestId, `Fitting ${request.algorithm} to the current seeded rows and explaining this exact point locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset, builtin_feature_names
from confluence_ml.algorithms.prediction_explanation import compute_classification_prediction_explanation_from_data

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = compute_classification_prediction_explanation_from_data(
    request["algorithm"], request["hyperparameters"], X, y, request["point"], builtin_feature_names(request["dataset_name"], X.shape[1])
)
json.dumps({
    "result": result,
    "provenance": {"engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
        "numpy_version": __import__("numpy").__version__, "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}"}
})
`);
    pyodide.globals.delete("confluence_request_json");
    const output = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", output);
    return;
  }
  if (request.operation === "pca-explore") {
    sendProgress(requestId, "Generating the selected seeded dataset and fitting the shared unscaled PCA analysis locally…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import sklearn
import numpy as np
from confluence_ml.datasets.visualization import generate_builtin_dataset, builtin_feature_names
from confluence_ml.algorithms.pca_explorer import explore_pca

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = explore_pca(X, y, builtin_feature_names(request["dataset_name"], X.shape[1]), request["n_components"])
result["cache_hit"] = False
json.dumps({"result": result, "provenance": {
    "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
    "python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__,
    "numpy_version": np.__version__, "scikit_image_version": None, "seed": 42,
    "ml_core_sha256": "${CORE_WHEEL_SHA256}"
}})
`);
    pyodide.globals.delete("confluence_request_json");
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", JSON.parse(resultJson));
    return;
  }
  if (request.operation === "dim-reduction") {
    sendProgress(requestId, `Generating ${request.dataset_name} and fitting ${request.algorithm} locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.dim_reduction import fit_and_reduce

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
embedding, info = fit_and_reduce(request["algorithm"], request["hyperparameters"], X, request["n_components"], y)
json.dumps({
    "embedding": embedding.tolist(),
    "points": {"X": X.tolist(), "y": y.tolist()},
    "algorithm": request["algorithm"],
    "info": info,
    "cache_hit": False,
})
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: 42,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "classification-learning-curve") {
    sendProgress(requestId, `Generating seeded ${request.dataset_name} observations and evaluating ten stratified training sizes locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.algorithms.metrics import compute_classification_learning_curve_from_data
from confluence_ml.datasets.visualization import generate_builtin_dataset

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = compute_classification_learning_curve_from_data(request["algorithm"], request["hyperparameters"], X, y)
json.dumps({
    "result": result,
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0],
        "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__,
        "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}",
    },
})
`);
    pyodide.globals.delete("confluence_request_json");
    const output = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", output);
    return;
  }
  if (request.operation === "classification-cross-validation") {
    sendProgress(requestId, `Fitting ${request.n_folds} stratified folds and their measured 50×50 decision surfaces locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from skimage.measure import find_contours
from confluence_ml.algorithms.metrics import compute_classification_cross_validation_from_data
from confluence_ml.datasets.visualization import generate_builtin_dataset

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = compute_classification_cross_validation_from_data(
    request["algorithm"], request["hyperparameters"], X, y,
    n_folds=request["n_folds"],
    contour_extractor=lambda grid: [contour.tolist() for contour in find_contours(grid, level=0.5)],
)
json.dumps({
    "result": result,
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0],
        "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__,
        "scikit_image_version": __import__("skimage").__version__, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}",
    },
})
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", result);
    return;
  }
  if (request.operation === "classification-coefficients") {
    sendProgress(requestId, `Fitting ${request.algorithm} to ${request.n_samples} seeded rows and extracting its measured coefficient or importance values locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.algorithms.metrics import compute_classification_coefficients_from_data
from confluence_ml.datasets.visualization import generate_builtin_dataset

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = compute_classification_coefficients_from_data(request["algorithm"], request["hyperparameters"], X, y)
json.dumps({
    "result": result,
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0],
        "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__,
        "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}",
    },
})
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", result);
    return;
  }
  if (request.operation === "classification-metrics") {
    sendProgress(requestId, `Generating seeded ${request.dataset_name} observations and computing stratified out-of-fold classification metrics locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.algorithms.metrics import compute_classification_metrics
from confluence_ml.datasets.visualization import generate_builtin_dataset

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = compute_classification_metrics(request["algorithm"], request["hyperparameters"], X, y)
json.dumps({
    "result": result,
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0],
        "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__,
        "scikit_image_version": None, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}",
    },
})
`);
    pyodide.globals.delete("confluence_request_json");
    const output = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", output);
    return;
  }
  if (request.operation === "synthetic-classification" || request.operation === "builtin-classification") {
    const isBuiltin = request.operation === "builtin-classification";
    sendProgress(requestId, isBuiltin
      ? `Loading the bundled scikit-learn ${request.dataset_name} rows and fitting ${request.algorithm} locally…`
      : `Generating seeded ${request.dataset_name} data and fitting ${request.algorithm} locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
import skimage
from skimage.measure import find_contours
from confluence_ml.algorithms.classification import run_uploaded_classification_visualization, SYNTHETIC_SCALE_SENSITIVE_CLASSIFIERS
from confluence_ml.datasets.visualization import generate_builtin_dataset, builtin_feature_names

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
if request["operation"] == "builtin-classification":
    from sklearn.datasets import load_breast_cancer, load_iris, load_wine
    loaders = {"iris": load_iris, "wine": load_wine, "breast-cancer": load_breast_cancer}
    loader = loaders[request["dataset_name"]]
    registered_data = loader()
    source_labels = np.unique(y)
    y = np.searchsorted(source_labels, y).astype(int)
    class_names = [str(registered_data.target_names[int(label)]) for label in source_labels]
    feature_names = [builtin_feature_names(request["dataset_name"], X.shape[1])[index] for index in range(X.shape[1])]
else:
    class_names = [f"Class {index}" for index in range(int(len(np.unique(y))))]
    feature_names = builtin_feature_names(request["dataset_name"], X.shape[1])
output = run_uploaded_classification_visualization(
    X, y, request["algorithm"], request["hyperparameters"], request["resolution"],
    minimum_resolution=10,
    apply_algorithm_scaling=request["algorithm"] in SYNTHETIC_SCALE_SENSITIVE_CLASSIFIERS,
)
grid = np.asarray(output["grid"], dtype=float)
class_count = int(len(np.unique(y)))
output["viz_metadata"]["class_names"] = class_names
output["viz_metadata"]["feature_names"] = feature_names
json.dumps({
    "result": {
        "grid": output["grid"],
        "contour_lines": [contour.tolist() for contour in find_contours(grid, level=0.5)] if class_count == 2 else [],
        "points": {"X": output["points_x"], "y": output["points_y"]},
        "algorithm": request["algorithm"], "cache_hit": False,
        "grid_bounds": output["grid_bounds"], "viz_metadata": output["viz_metadata"],
    },
    "provenance": {
        "engine": "Pyodide Web Worker", "pyodide_version": "${PYODIDE_VERSION}",
        "python_version": __import__("sys").version.split()[0],
        "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__,
        "scikit_image_version": skimage.__version__, "seed": 42,
        "ml_core_sha256": "${CORE_WHEEL_SHA256}",
    },
})
`);
    pyodide.globals.delete("confluence_request_json");
    const output = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", output);
    return;
  }
  if (request.operation === "uploaded-classification") {
    sendProgress(requestId, "Running the selected classifier locally on the mapped CSV rows…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
from skimage.measure import find_contours
from confluence_ml.algorithms.classification import run_uploaded_classification_visualization
request = json.loads(confluence_request_json)
output = run_uploaded_classification_visualization(
    np.asarray(request["X"], dtype=float), np.asarray(request["y"], dtype=int),
    request["algorithm"], request["hyperparameters"], request["resolution"])
grid = np.asarray(output["grid"], dtype=float)
result = {
    "grid": output["grid"],
    "contour_lines": [] if len(request["class_names"]) > 2 else [contour.tolist() for contour in find_contours(grid, level=0.5)],
    "points": {"X": output["points_x"], "y": output["points_y"]},
    "algorithm": request["algorithm"], "cache_hit": False,
    "grid_bounds": output["grid_bounds"],
    "viz_metadata": {**output["viz_metadata"], "feature_names": request["feature_names"], "class_names": request["class_names"]}}
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", { result, provenance: {
      engine: "Pyodide Web Worker", pyodide_version: PYODIDE_VERSION,
      python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
      scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
      numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
      scikit_image_version: pyodide.runPython("import skimage; skimage.__version__"),
      seed: 42, ml_core_sha256: CORE_WHEEL_SHA256,
    }});
    return;
  }
  if (request.operation === "autopsy") {
    sendProgress(requestId, isBuiltinClassificationDataset(request.dataset_name)
      ? `Loading bundled scikit-learn ${request.dataset_name} rows and fitting on the training split locally…`
      : "Generating the seeded dataset and fitting on the training split locally…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.autopsy import build_failure_autopsy
from confluence_ml.algorithms.classification import build_autopsy_classifier

request = json.loads(confluence_request_json)
is_registered = request["dataset_name"] in {"iris", "wine", "breast-cancer"}
noise = 0.0 if is_registered else request["noise"]
X, y = generate_builtin_dataset(
    request["dataset_name"], n_samples=request["n_samples"], noise=noise,
    stratified=is_registered, random_state=request["random_state"],
)
if is_registered:
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from confluence_ml.algorithms.classification import SYNTHETIC_SCALE_SENSITIVE_CLASSIFIERS
    from confluence_ml.datasets.visualization import builtin_feature_names
    feature_names = builtin_feature_names(request["dataset_name"], X.shape[1])
    classifier = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
    estimator = Pipeline([("scale", StandardScaler()), ("classifier", classifier)]) if request["algorithm"] in SYNTHETIC_SCALE_SENSITIVE_CLASSIFIERS else classifier
else:
    feature_names = ["Feature 1", "Feature 2"]
    estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = build_failure_autopsy(
    estimator, X, y, feature_names,
    algorithm=request["algorithm"], hyperparameters=request["hyperparameters"],
    dataset_name=request["dataset_name"], noise=noise, n_samples=len(X),
    requested_n_samples=request["n_samples"], test_fraction=request["test_fraction"],
    random_state=request["random_state"], max_cases=request["max_cases"],
    neighbor_count=request["neighbor_count"], engine="Pyodide Web Worker",
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: result.provenance.python_version,
        scikit_learn_version: result.provenance.scikit_learn_version,
        numpy_version: result.provenance.numpy_version,
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "uploaded-autopsy") {
    sendProgress(requestId, "Splitting the mapped rows, fitting preprocessing on training rows and inspecting the untouched holdout locally…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from confluence_ml.algorithms.autopsy import build_failure_autopsy
from confluence_ml.algorithms.classification import build_autopsy_classifier
request = json.loads(confluence_request_json)
X = np.asarray(request["X"], dtype=float)
y = np.asarray(request["y"], dtype=int)
estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier(request["algorithm"], request["hyperparameters"]))])
result = build_failure_autopsy(
    estimator, X, y, request["feature_names"],
    algorithm=request["algorithm"], hyperparameters=request["hyperparameters"],
    dataset_name="uploaded-csv", noise=0.0, n_samples=len(X),
    requested_n_samples=len(X), test_fraction=request["test_fraction"],
    random_state=request["random_state"], max_cases=request["max_cases"],
    neighbor_count=request["neighbor_count"], engine="Pyodide Web Worker",
)
for failure in result["failures"]:
    failure["source_row_id"] = request["row_ids"][failure["sample_id"]]
holdout_sample_ids = result["split"]["holdout_sample_ids"]
if (len(holdout_sample_ids) != result["split"]["test_size"] or any(
    not isinstance(sample_id, int) or sample_id < 0 or sample_id >= len(request["row_ids"])
    for sample_id in holdout_sample_ids
)):
    raise ValueError("Local Autopsy returned an invalid ordered holdout identity.")
holdout_source_row_ids = [request["row_ids"][sample_id] for sample_id in holdout_sample_ids]
source_prefix = request["source_sha256"].lower() + ":"
if any(not row_id.lower().startswith(source_prefix) for row_id in holdout_source_row_ids):
    raise ValueError("Local Autopsy holdout rows do not match the uploaded CSV fingerprint.")
result["local_source_identity"] = {
    "kind": "uploaded-csv",
    "source_sha256": request["source_sha256"].lower(),
    "row_count": len(request["row_ids"]),
    "holdout_source_row_ids": holdout_source_row_ids,
}
result["provenance"]["scikit_learn_version"] = sklearn.__version__
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", { result, provenance: {
      engine: "Pyodide Web Worker", pyodide_version: PYODIDE_VERSION,
      python_version: result.provenance.python_version,
      scikit_learn_version: result.provenance.scikit_learn_version,
      numpy_version: result.provenance.numpy_version, scikit_image_version: null,
      seed: request.random_state, ml_core_sha256: CORE_WHEEL_SHA256,
    }});
    return;
  }
  if (request.operation === "uploaded-permutation") {
    sendProgress(requestId, `Fitting ${request.algorithm} with training-only scaling, then permuting mapped features on the untouched holdout…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.permutation import held_out_permutation_importance

request = json.loads(confluence_request_json)
X = np.asarray(request["X"], dtype=float)
y = np.asarray(request["y"], dtype=int)
estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier(request["algorithm"], request["hyperparameters"]))])
result = held_out_permutation_importance(
    estimator, X, y, request["feature_names"], scoring=request["scoring"],
    n_repeats=request["n_repeats"], random_state=request["random_state"],
)
json.dumps({"result": result, "scikit_learn_version": sklearn.__version__})
`);
    pyodide.globals.delete("confluence_request_json");
    const output = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", { result: output.result, provenance: {
      engine: "Pyodide Web Worker", pyodide_version: PYODIDE_VERSION,
      python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
      scikit_learn_version: output.scikit_learn_version,
      numpy_version: pyodide.runPython("import numpy; numpy.__version__"), scikit_image_version: null,
      seed: request.random_state, ml_core_sha256: CORE_WHEEL_SHA256,
    }});
    return;
  }
  if (request.operation === "permutation") {
    sendProgress(requestId, `Fitting ${request.algorithm} on the stratified training rows and shuffling held-out features locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.permutation import held_out_permutation_importance

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_permutation_importance(
    estimator, X, y, ["Feature 1", "Feature 2"], scoring=request["scoring"],
    n_repeats=request["n_repeats"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "counterfactual") {
    sendProgress(requestId, `Fitting ${request.algorithm} on training rows and searching a single-feature counterfactual for the first misclassified holdout sample locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.counterfactuals import held_out_counterfactual

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_counterfactual(
    estimator, X, y, ["Feature 1", "Feature 2"],
    immutable_feature_index=request["immutable_feature_index"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "multiclass-counterfactual") {
    sendProgress(requestId, `Fitting ${request.algorithm} on training rows and searching a single-feature counterfactual (toward the true class) for the first misclassified multiclass holdout sample locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.multiclass_counterfactuals import held_out_multiclass_counterfactual

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_multiclass_counterfactual(
    estimator, X, y, ["Feature 1", "Feature 2"],
    immutable_feature_index=request["immutable_feature_index"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "partial-dependence") {
    sendProgress(requestId, `Fitting ${request.algorithm} on training rows and averaging holdout predictions over the Feature ${request.feature_index + 1} grid locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.partial_dependence import held_out_partial_dependence

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_partial_dependence(
    estimator, X, y, ["Feature 1", "Feature 2"], request["feature_index"],
    grid_points=request["grid_points"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "multiclass-partial-dependence") {
    sendProgress(requestId, `Fitting ${request.algorithm} on training rows and averaging per-class holdout predictions over the Feature ${request.feature_index + 1} grid locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.multiclass_pdp import held_out_multiclass_partial_dependence

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_multiclass_partial_dependence(
    estimator, X, y, ["Feature 1", "Feature 2"], request["feature_index"],
    grid_points=request["grid_points"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "imbalance") {
    sendProgress(requestId, `Fitting ${request.algorithm} on prevalence-adjusted training rows and sweeping thresholds on the untouched holdout locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.imbalance import held_out_imbalance_diagnostics

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_imbalance_diagnostics(
    estimator, X, y, ["Feature 1", "Feature 2"],
    target_prevalence=request["target_prevalence"], resampling=request["resampling"],
    class_weight=request["class_weight"], threshold=request["threshold"],
    cost_false_positive=request["cost_false_positive"], cost_false_negative=request["cost_false_negative"],
    random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "hyperparameter-search") {
    sendProgress(requestId, `Sweeping ${request.param_name} for ${request.algorithm} on the validation split locally; the test split stays untouched until the winner is refit…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.hyperparameter_search import held_out_hyperparameter_search

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_hyperparameter_search(
    estimator, X, y, ["Feature 1", "Feature 2"],
    param_name=request["param_name"], param_values=request["param_values"],
    scoring=request["scoring"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "hyperparameter-grid-search") {
    sendProgress(requestId, `Sweeping the ${Object.keys(request.param_grid).join(" × ")} grid for ${request.algorithm} on the validation split locally; the test split stays untouched until the winner is refit…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.hyperparameter_search import held_out_grid_search

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_grid_search(
    estimator, X, y, ["Feature 1", "Feature 2"],
    param_grid=request["param_grid"],
    scoring=request["scoring"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "bias-variance") {
    sendProgress(requestId, `Refitting ${request.algorithm} on bootstrap resamples of the training split locally to decompose holdout Brier score into bias², variance, and residual…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.bias_variance import bias_variance_decomposition

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = bias_variance_decomposition(
    estimator, X, y, ["Feature 1", "Feature 2"],
    n_bootstrap=request["n_bootstrap"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "anomaly") {
    sendProgress(requestId, `Fitting ${request.detector} on the clean training split and scoring planted anomalies on the untouched holdout locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.anomaly import held_out_anomaly_diagnostics

request = json.loads(confluence_request_json)
X, _y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = held_out_anomaly_diagnostics(
    X, ["Feature 1", "Feature 2"],
    detector=request["detector"], contamination=request["contamination"],
    n_anomalies=request["n_anomalies"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "active-learning") {
    sendProgress(requestId, `Running uncertainty-vs-random query rounds from the same seeded labeled start; the holdout is never queried…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.active_learning import held_out_active_learning_curve

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
result = held_out_active_learning_curve(
    X, y, ["Feature 1", "Feature 2"],
    initial_labeled=request["initial_labeled"], batch_size=request["batch_size"],
    rounds=request["rounds"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "shapley") {
    sendProgress(requestId, `Enumerating all coalitions for holdout sample ${request.sample_index} against a ${request.background_size}-row background locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.shapley import held_out_shapley_attribution

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_shapley_attribution(
    estimator, X, y, ["Feature 1", "Feature 2"],
    sample_index=request["sample_index"], background_size=request["background_size"],
    random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "multiclass-shapley") {
    sendProgress(requestId, `Enumerating all coalitions per class for holdout sample ${request.sample_index} against a ${request.background_size}-row background locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.multiclass_shapley import held_out_multiclass_shapley_attribution

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_multiclass_shapley_attribution(
    estimator, X, y, ["Feature 1", "Feature 2"],
    sample_index=request["sample_index"], background_size=request["background_size"],
    random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "fitted-calibration") {
    sendProgress(requestId, `Fitting ${request.algorithm} on the train split, fitting the ${request.method} calibrator on the separate calibration split, and scoring both on the untouched test split locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.fitted_calibration import held_out_fitted_calibration

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_fitted_calibration(
    estimator, X, y, ["Feature 1", "Feature 2"],
    method=request["method"], n_bins=request["n_bins"],
    random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "multiclass-temperature-calibration") {
    sendProgress(requestId, `Fitting ${request.algorithm} on the train split, fitting a temperature on the separate calibration split, and scoring raw vs tempered probabilities on the untouched test split locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.multiclass_calibration import held_out_multiclass_temperature_calibration

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_multiclass_temperature_calibration(
    estimator, X, y, ["Feature 1", "Feature 2"],
    n_bins=request["n_bins"],
    random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "uploaded-calibration") {
    sendProgress(requestId, `Fitting ${request.algorithm} with training-only scaling, then measuring raw probabilities for mapped class ${request.class_names[1]} on the untouched holdout…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.calibration import held_out_calibration_diagnostics

request = json.loads(confluence_request_json)
estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier(request["algorithm"], request["hyperparameters"]))])
result = held_out_calibration_diagnostics(
    estimator, request["X"], request["y"], n_bins=request["n_bins"],
    random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "uploaded-multiclass-temperature-calibration") {
    sendProgress(requestId, `Fitting ${request.algorithm} with training-only scaling, fitting a temperature on the separate calibration split, and scoring raw vs tempered probabilities for ${request.class_names.length} mapped classes on the untouched test split locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.multiclass_calibration import held_out_multiclass_temperature_calibration

request = json.loads(confluence_request_json)
estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier(request["algorithm"], request["hyperparameters"]))])
result = held_out_multiclass_temperature_calibration(
    estimator, request["X"], request["y"], request["feature_names"],
    n_bins=request["n_bins"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "uploaded-multiclass-shapley") {
    sendProgress(requestId, `Fitting ${request.algorithm} with training-only scaling and enumerating per-class coalitions for holdout sample ${request.sample_index} against a ${request.background_size}-row background locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.multiclass_shapley import held_out_multiclass_shapley_attribution

request = json.loads(confluence_request_json)
estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier(request["algorithm"], request["hyperparameters"]))])
result = held_out_multiclass_shapley_attribution(
    estimator, request["X"], request["y"], request["feature_names"],
    sample_index=request["sample_index"], background_size=request["background_size"],
    random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "uploaded-multiclass-partial-dependence") {
    sendProgress(requestId, `Fitting ${request.algorithm} with training-only scaling and averaging per-class holdout predictions over the ${request.feature_names[request.feature_index]} grid locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.multiclass_pdp import held_out_multiclass_partial_dependence

request = json.loads(confluence_request_json)
estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier(request["algorithm"], request["hyperparameters"]))])
result = held_out_multiclass_partial_dependence(
    estimator, request["X"], request["y"], request["feature_names"], request["feature_index"],
    grid_points=request["grid_points"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "uploaded-multiclass-counterfactual") {
    sendProgress(requestId, `Fitting ${request.algorithm} with training-only scaling and searching a single-feature counterfactual toward the true class for the first misclassified mapped multiclass holdout sample locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.multiclass_counterfactuals import held_out_multiclass_counterfactual

request = json.loads(confluence_request_json)
estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier(request["algorithm"], request["hyperparameters"]))])
result = held_out_multiclass_counterfactual(
    estimator, request["X"], request["y"], request["feature_names"],
    immutable_feature_index=request["immutable_feature_index"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "calibration") {
    sendProgress(requestId, `Fitting ${request.algorithm} on training rows and measuring raw probabilities on the untouched holdout…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.calibration import held_out_calibration_diagnostics

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_calibration_diagnostics(
    estimator, X, y, n_bins=request["n_bins"], random_state=request["random_state"]
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "uploaded-fairness") {
    sendProgress(requestId, `Fitting ${request.algorithm} with training-only scaling, then measuring the selected mapped feature slices on the untouched holdout…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.fairness import held_out_group_diagnostics

request = json.loads(confluence_request_json)
estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier(request["algorithm"], request["hyperparameters"]))])
result = held_out_group_diagnostics(
    estimator, request["X"], request["y"], request["feature_names"],
    group_feature_index=request["group_feature_index"],
    group_quantile=request["group_quantile"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", { result, provenance: {
      engine: "Pyodide Web Worker", pyodide_version: PYODIDE_VERSION,
      python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
      scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
      numpy_version: pyodide.runPython("import numpy; numpy.__version__"), scikit_image_version: null,
      seed: request.random_state, ml_core_sha256: CORE_WHEEL_SHA256,
    }});
    return;
  }
  if (request.operation === "fairness") {
    sendProgress(requestId, `Fitting ${request.algorithm} on a stratified training split and measuring user-selected feature slices on the holdout…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.fairness import held_out_group_diagnostics

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_group_diagnostics(
    estimator, X, y, ["Feature 1", "Feature 2"],
    group_feature_index=0 if request["group_feature"] == "feature-1" else 1,
    group_quantile=request["group_quantile"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "robustness") {
    sendProgress(requestId, `Fitting ${request.algorithm} on training rows, then measuring the controlled ${request.shift_kind} shift on a separate holdout…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.robustness import held_out_shift_diagnostics

request = json.loads(confluence_request_json)
X, y = generate_builtin_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
estimator = build_autopsy_classifier(request["algorithm"], request["hyperparameters"])
result = held_out_shift_diagnostics(
    estimator, X, y, ["Feature 1", "Feature 2"],
    shift_kind=request["shift_kind"],
    shift_feature_index=0 if request["shift_feature"] == "feature-1" else 1,
    shift_value=request["shift_value"],
    positive_prevalence=request["positive_prevalence"],
    random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "uploaded-robustness") {
    sendProgress(requestId, `Fitting ${request.algorithm} on the mapped CSV training rows and measuring the controlled ${request.shift_kind} shift on its untouched holdout locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.robustness import held_out_shift_diagnostics

request = json.loads(confluence_request_json)
estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier(request["algorithm"], request["hyperparameters"]))])
result = held_out_shift_diagnostics(
    estimator, request["X"], request["y"], request["feature_names"],
    row_ids=request["row_ids"],
    shift_kind=request["shift_kind"],
    shift_feature_index=request["shift_feature_index"],
    shift_value=request["shift_value"],
    standardized_shift=True,
    positive_prevalence=request["positive_prevalence"],
    random_state=request["random_state"],
)
result["provenance"] = {"python_version": __import__("sys").version.split()[0], "scikit_learn_version": sklearn.__version__}
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", { result, provenance: {
      engine: "Pyodide Web Worker", pyodide_version: PYODIDE_VERSION,
      python_version: result.provenance.python_version, scikit_learn_version: result.provenance.scikit_learn_version,
      numpy_version: pyodide.runPython("import numpy; numpy.__version__"), scikit_image_version: null,
      seed: request.random_state, ml_core_sha256: CORE_WHEEL_SHA256,
    }});
    return;
  }
  if (request.operation === "uploaded-pipeline") {
    if (!["csv", "tsv", "txt", "json"].includes(request.source_format)) throw new Error("The uploaded pipeline source format is invalid.");
    sendProgress(requestId, "Splitting the mapped CSV rows first; imputation, scaling, feature selection, PCA and the classifier fit on training rows only…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.algorithms.pipeline import run_mapped_csv_pipeline_experiment

request = json.loads(confluence_request_json)
result = run_mapped_csv_pipeline_experiment(
    X=request["X"], y=request["y"], feature_names=request["feature_names"],
    target_name=request["target_name"], class_names=request["class_names"],
    source_sha256=request["source_sha256"], row_ids=request["row_ids"],
    source_row_count=request["source_row_count"], excluded_row_count=request["excluded_row_count"],
    excluded_blank_target_count=request["excluded_blank_target_count"],
    excluded_invalid_feature_row_count=request["excluded_invalid_feature_row_count"],
    missing_feature_cell_count=request["missing_feature_cell_count"],
    scaler=request["scaler"], select_features=request["select_features"],
    pca_components=request["pca_components"], classifier=request["classifier"],
    hyperparameters=request["hyperparameters"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (result.dataset) result.dataset.source_format = request.source_format;
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "pipeline") {
    sendProgress(requestId, request.leakage
      ? "Running the explicitly labeled teaching example: transforms and feature selection see all rows before the split…"
      : "Splitting the mixed table first, then fitting imputation, encoding, scaling, selection, PCA and model on training rows…");
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.algorithms.pipeline import run_pipeline_experiment

request = json.loads(confluence_request_json)
result = run_pipeline_experiment(
    dataset_kind=request["dataset_kind"], n_samples=request["n_samples"],
    n_features=request["n_features"], scaler=request["scaler"],
    select_features=request["select_features"], pca_components=request["pca_components"],
    classifier=request["classifier"], hyperparameters=request["hyperparameters"],
    leakage=request["leakage"], random_state=request["random_state"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: request.random_state,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "regression") {
    sendProgress(requestId, `Loading ${request.dataset_name === "sine" ? "seeded sine" : "bundled sklearn Diabetes"} regression data, preparing its displayed feature space and fitting ${request.algorithm} locally${request.algorithm === "gaussian-process-regressor" ? " with posterior standard deviation" : ""}…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.regression import make_regression_dataset
from confluence_ml.algorithms.regression import fit_regression_grid, prepare_regression_visualization_features
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid

request = json.loads(confluence_request_json)
X, y = make_regression_dataset(dataset_name=request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
X_2d, metadata = prepare_regression_visualization_features(X, request["algorithm"], request["dataset_name"])
bounds = compute_grid_bounds(X_2d)
xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), request["resolution"])
grid, uncertainty_grid = fit_regression_grid(request["algorithm"], request["hyperparameters"], X_2d, y, xx, yy, return_uncertainty=True)
json.dumps({
    "grid": grid.tolist(),
    "uncertainty_grid": uncertainty_grid.tolist() if uncertainty_grid is not None else None,
    "points": {"X": X_2d.tolist(), "y": y.tolist()},
    "algorithm": request["algorithm"],
    "cache_hit": False,
    "grid_bounds": {"x_min": float(bounds[0]), "x_max": float(bounds[1]), "y_min": float(bounds[2]), "y_max": float(bounds[3])},
    "viz_metadata": metadata,
})
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: 42,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "regression-metrics") {
    sendProgress(requestId, `Loading ${request.dataset_name === "sine" ? "seeded sine" : "bundled sklearn Diabetes"} observations and computing shuffled five-fold out-of-fold regression metrics locally…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.algorithms.regression import compute_regression_metrics

request = json.loads(confluence_request_json)
result = compute_regression_metrics(
    request["algorithm"], request["hyperparameters"], request["dataset_name"],
    noise=request["noise"], n_samples=request["n_samples"],
)
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: 42,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
  if (request.operation === "regression-learning-curve" || request.operation === "regression-cross-validation") {
    const operation = request.operation;
    const datasetLabel = request.dataset_name === "sine" ? "seeded sine" : "bundled sklearn Diabetes";
    sendProgress(requestId, operation === "regression-learning-curve"
      ? `Evaluating ten shuffled training sizes over ${datasetLabel} observations in the local worker…`
      : `Evaluating ${request.n_folds} shuffled folds over ${datasetLabel} observations in the local worker…`);
    pyodide.globals.set("confluence_request_json", JSON.stringify(request));
    const resultJson = await pyodide.runPythonAsync(`
import json
from confluence_ml.datasets.regression import make_regression_dataset
from confluence_ml.algorithms.regression import compute_regression_learning_curve_from_data, compute_regression_cross_validation_from_data

request = json.loads(confluence_request_json)
X, y = make_regression_dataset(request["dataset_name"], n_samples=request["n_samples"], noise=request["noise"])
if request["operation"] == "regression-learning-curve":
    result = compute_regression_learning_curve_from_data(request["algorithm"], request["hyperparameters"], X, y)
else:
    result = compute_regression_cross_validation_from_data(request["algorithm"], request["hyperparameters"], X, y, n_folds=request["n_folds"])
json.dumps(result)
`);
    pyodide.globals.delete("confluence_request_json");
    const result = JSON.parse(resultJson);
    if (canceledRequests.has(requestId)) return;
    sendEvent(requestId, "result", {
      result,
      provenance: {
        engine: "Pyodide Web Worker",
        pyodide_version: PYODIDE_VERSION,
        python_version: pyodide.runPython("import sys; sys.version.split()[0]"),
        scikit_learn_version: pyodide.runPython("import sklearn; sklearn.__version__"),
        numpy_version: pyodide.runPython("import numpy; numpy.__version__"),
        scikit_image_version: null,
        seed: 42,
        ml_core_sha256: CORE_WHEEL_SHA256,
      },
    });
    return;
  }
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
    return;
  }

self.onmessage = async (event) => {
  const message = event.data || {};
  if (message.type === "warm") {
    let ok = true;
    try {
      if (!warmPromise) warmPromise = getRuntime(0).then((pyodide) => ensurePackages(pyodide, 0, "warm"));
      await warmPromise;
    } catch {
      ok = false;
      warmPromise = undefined;
    }
    self.postMessage({ type: "warm-result", ok });
    return;
  }
  if (message.type === "capability-probe") {
    if (typeof message.probe_id !== "string" || !/^[a-f0-9-]{16,64}$/.test(message.probe_id)) return;
    const startedAt = performance.now();
    let value = 0x12345678;
    for (let index = 0; index < 20_000; index += 1) value = (Math.imul(value, 1664525) + 1013904223) >>> 0;
    let webassemblyReady = false;
    try {
      webassemblyReady = WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]));
    } catch {
      webassemblyReady = false;
    }
    self.postMessage({
      type: "capability-probe-result",
      probe_id: message.probe_id,
      workerReady: true,
      webassemblyReady,
      checksum: value,
      elapsedMs: Math.max(0, Math.round(performance.now() - startedAt)),
    });
    return;
  }

  const { protocol_version: protocolVersion, type, request_id: requestId, sequence, request } = message;
  if (!Number.isInteger(requestId) || requestId < 1) return;
  const validIdentity = (value) => typeof value === "string" && /^[A-Za-z0-9._:-]{1,96}$/.test(value);
  if (!requestContexts.has(requestId)) {
    requestContexts.set(requestId, {
      run_id: validIdentity(message.run_id) ? message.run_id : `worker-run-${requestId}`,
      attempt_id: validIdentity(message.attempt_id) ? message.attempt_id : `worker-attempt-${requestId}`,
    });
  }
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
    const context = requestContexts.get(requestId);
    if (!context || context.run_id !== message.run_id || context.attempt_id !== message.attempt_id) return;
    sendEvent(requestId, "cancel_requested");
    canceledRequests.add(requestId);
    sendEvent(requestId, "canceled");
    return;
  }
  if (type !== "run" || terminalRequests.has(requestId) || queuedRequests.has(requestId) || requestSequences.has(requestId)) return;
  if (queuedRequests.size >= MAX_IN_FLIGHT_REQUESTS) {
    sendEvent(requestId, "error", { message: "The local worker is at its bounded in-flight request limit." });
    return;
  }

  requestStartedAt.set(requestId, performance.now());
  // Pyodide exposes one mutable Python global namespace and isn't safe to run
  // independent experiments concurrently. Keep a small FIFO so each request
  // owns its globals until the corresponding result has been serialized.
  queuedRequests.add(requestId);
  sendEvent(requestId, "queued", { message: "Experiment accepted in the local worker queue." });
  const currentRun = runQueue.then(async () => {
    try {
      if (terminalRequests.has(requestId)) return;
      sendEvent(requestId, "started");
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
