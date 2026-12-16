import asyncio
import logging
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from ..models.schemas import ExplainPredictionRequest
from ..algorithms.datasets import generate_dataset
from ..algorithms.autopsy import build_legacy_training_error_autopsy
from confluence_ml.algorithms.training_playground import (
    SUPPORTED_TRAINING_PLAYGROUND_ALGORITHMS,
    iter_training_playground_frames,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["training"])


# --- WebSocket Training Playground ---

@router.websocket("/ws/training-playground")
async def training_playground(ws: WebSocket):
    await ws.accept()
    try:
        data = await ws.receive_json()
        if not isinstance(data, dict):
            await ws.send_json({"type": "error", "message": "Invalid format"})
            return

        algorithm = data.get("algorithm", "")
        params = data.get("hyperparameters", {})
        if not isinstance(params, dict):
            params = {}
        dataset_name = data.get("dataset_name", "blobs")
        resolution = min(int(data.get("resolution", 80)), 120)
        noise = float(data.get("noise", 0.5))
        n_samples = min(int(data.get("n_samples", 300)), 5000)

        params["n_estimators"] = min(int(params.get("n_estimators", 50)), 200)
        params["max_depth"] = min(int(params.get("max_depth", 10)), 20)
        params["n_epochs"] = min(int(params.get("n_epochs", 30)), 100)
        params["max_epochs"] = min(int(params.get("max_epochs", 30)), 100)
        params["hidden_layer_sizes"] = min(int(params.get("hidden_layer_sizes", 50)), 200)
        params["max_k"] = min(int(params.get("max_k", 15)), 30)

        X, y = await asyncio.to_thread(generate_dataset, dataset_name, n_samples=n_samples, noise=noise)

        if X.shape[1] > 2:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2, random_state=42)
            X = pca.fit_transform(X)

        if algorithm not in SUPPORTED_TRAINING_PLAYGROUND_ALGORITHMS:
            await ws.send_json({"type": "error", "message": f"Not available for {algorithm}. Available: {sorted(SUPPORTED_TRAINING_PLAYGROUND_ALGORITHMS)}"})
            return

        frames = iter_training_playground_frames(algorithm, X, y, params, resolution)
        while True:
            frame = await asyncio.to_thread(next, frames, None)
            if frame is None:
                break
            await ws.send_json(frame)
            await asyncio.sleep(0.08)
        await ws.send_json({"type": "done"})

    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("Training playground error")
        try:
            await ws.send_json({"type": "error", "message": "An error occurred"})
        except Exception:
            pass
    finally:
        try:
            await ws.close()
        except Exception:
            pass


# --- Wrong Predictions Analyzer ---

@router.post("/wrong-predictions")
async def analyze_wrong_predictions(request: ExplainPredictionRequest):
    X, y = await asyncio.to_thread(
        generate_dataset, request.dataset_name,
        n_samples=request.n_samples, noise=request.noise
    )

    from ..datasets.registry import DatasetRegistry
    feature_names = [f"Feature {i+1}" for i in range(X.shape[1])]
    if DatasetRegistry.exists(request.dataset_name):
        feature_names = DatasetRegistry.get(request.dataset_name).feature_names
    return await asyncio.to_thread(
        build_legacy_training_error_autopsy,
        request.algorithm, X, y, feature_names, request.hyperparameters,
    )
