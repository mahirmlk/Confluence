import json
import asyncio
import logging
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from ..algorithms.datasets import generate_dataset
from ..grid import generate_meshgrid, compute_grid_bounds
from confluence_ml.algorithms.training_playground import (
    extract_tree_structure as extract_shared_tree_structure,
    iter_training_playground_frames,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["streaming"])


async def stream_boosting_frames(ws: WebSocket, algorithm: str, params: dict, dataset_name: str, resolution: int, noise: float = 0.5, n_samples: int = 300):
    X, y = generate_dataset(dataset_name, n_samples=n_samples, noise=noise)
    x_min, x_max, y_min, y_max = compute_grid_bounds(X)
    xx, yy = generate_meshgrid((x_min, x_max), (y_min, y_max), resolution)

    n_estimators = int(params.get("n_estimators", 50))
    step = max(1, n_estimators // 20)

    if algorithm == "adaboost":
        from sklearn.ensemble import AdaBoostClassifier
        model = AdaBoostClassifier(n_estimators=1, random_state=42)
    elif algorithm == "gradient-boosting":
        from sklearn.ensemble import GradientBoostingClassifier
        model = GradientBoostingClassifier(n_estimators=1, random_state=42, warm_start=True)
    else:
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=1, random_state=42, warm_start=True)

    for n_trees in range(1, n_estimators + 1, step):
        if algorithm == "adaboost":
            model.set_params(n_estimators=n_trees)
        elif algorithm == "gradient-boosting":
            model.set_params(n_estimators=n_trees)
        else:
            model.set_params(n_estimators=n_trees)

        await asyncio.to_thread(model.fit, X, y)
        grid_points = np.column_stack([xx.ravel(), yy.ravel()])
        probas = await asyncio.to_thread(model.predict_proba, grid_points)
        if probas.shape[1] == 2:
            grid = probas[:, 1].reshape(xx.shape)
        else:
            grid = probas.max(axis=1).reshape(xx.shape)

        await ws.send_json({
            "type": "frame",
            "step": n_trees,
            "total_steps": n_estimators,
            "grid": grid.tolist(),
        })
        await asyncio.sleep(0.1)

    await ws.send_json({"type": "done"})


async def stream_gradient_descent_frames(ws: WebSocket, params: dict, dataset_name: str, resolution: int, noise: float = 0.5, n_samples: int = 300):
    from sklearn.linear_model import SGDClassifier

    X, y = generate_dataset(dataset_name, n_samples=n_samples, noise=noise)
    x_min, x_max, y_min, y_max = compute_grid_bounds(X)
    xx, yy = generate_meshgrid((x_min, x_max), (y_min, y_max), resolution)

    n_epochs = int(params.get("n_epochs", 20))
    model = SGDClassifier(loss="log_loss", random_state=42, warm_start=True)

    for epoch in range(1, n_epochs + 1):
        await asyncio.to_thread(model.fit, X, y)
        grid_points = np.column_stack([xx.ravel(), yy.ravel()])
        probas = await asyncio.to_thread(model.predict_proba, grid_points)
        if probas.shape[1] == 2:
            grid = probas[:, 1].reshape(xx.shape)
        else:
            grid = probas.max(axis=1).reshape(xx.shape)

        await ws.send_json({
            "type": "frame",
            "step": epoch,
            "total_steps": n_epochs,
            "grid": grid.tolist(),
        })
        await asyncio.sleep(0.15)

    await ws.send_json({"type": "done"})


async def stream_tree_growth_frames(ws: WebSocket, params: dict, dataset_name: str, resolution: int, noise: float = 0.5, n_samples: int = 300):
    from sklearn.tree import DecisionTreeClassifier

    X, y = generate_dataset(dataset_name, n_samples=n_samples, noise=noise)
    x_min, x_max, y_min, y_max = compute_grid_bounds(X)
    xx, yy = generate_meshgrid((x_min, x_max), (y_min, y_max), resolution)

    max_depth = int(params.get("max_depth", 10))

    for depth in range(1, max_depth + 1):
        model = DecisionTreeClassifier(max_depth=depth, random_state=42)
        await asyncio.to_thread(model.fit, X, y)
        grid_points = np.column_stack([xx.ravel(), yy.ravel()])
        probas = await asyncio.to_thread(model.predict_proba, grid_points)
        if probas.shape[1] == 2:
            grid = probas[:, 1].reshape(xx.shape)
        else:
            grid = probas.max(axis=1).reshape(xx.shape)

        await ws.send_json({
            "type": "frame",
            "step": depth,
            "total_steps": max_depth,
            "grid": grid.tolist(),
        })
        await asyncio.sleep(0.2)

    await ws.send_json({"type": "done"})


async def stream_mlp_frames(ws: WebSocket, params: dict, dataset_name: str, resolution: int, noise: float = 0.5, n_samples: int = 300):
    from sklearn.neural_network import MLPClassifier

    X, y = generate_dataset(dataset_name, n_samples=n_samples, noise=noise)
    x_min, x_max, y_min, y_max = compute_grid_bounds(X)
    xx, yy = generate_meshgrid((x_min, x_max), (y_min, y_max), resolution)

    max_epochs = int(params.get("max_epochs", 50))
    model = MLPClassifier(
        hidden_layer_sizes=(int(params.get("hidden_layer_sizes", 100)),),
        max_iter=1, warm_start=True, random_state=42
    )

    for epoch in range(1, max_epochs + 1):
        await asyncio.to_thread(model.fit, X, y)
        grid_points = np.column_stack([xx.ravel(), yy.ravel()])
        probas = await asyncio.to_thread(model.predict_proba, grid_points)
        if probas.shape[1] == 2:
            grid = probas[:, 1].reshape(xx.shape)
        else:
            grid = probas.max(axis=1).reshape(xx.shape)

        await ws.send_json({
            "type": "frame",
            "step": epoch,
            "total_steps": max_epochs,
            "grid": grid.tolist(),
        })
        await asyncio.sleep(0.1)

    await ws.send_json({"type": "done"})


STAGED_ALGORITHMS = {
    "adaboost": stream_boosting_frames,
    "gradient-boosting": stream_boosting_frames,
    "random-forest": stream_boosting_frames,
    "sgd": stream_gradient_descent_frames,
    "decision-tree": stream_tree_growth_frames,
    "mlp": stream_mlp_frames,
}


@router.websocket("/ws/stream")
async def stream_training(websocket: WebSocket):
    await websocket.accept()
    try:
        data = await websocket.receive_json()
        if not isinstance(data, dict):
            await websocket.send_json({"type": "error", "message": "Invalid message format"})
            return

        algorithm = data.get("algorithm", "")
        params = data.get("hyperparameters", {})
        if not isinstance(params, dict):
            params = {}
        dataset_name = data.get("dataset_name", "blobs")
        resolution = min(int(data.get("resolution", 100)), 200)
        noise = float(data.get("noise", 0.5))
        n_samples = min(int(data.get("n_samples", 300)), 5000)
        params["n_estimators"] = min(int(params.get("n_estimators", 50)), 200)
        params["max_depth"] = min(int(params.get("max_depth", 10)), 20)
        params["n_epochs"] = min(int(params.get("n_epochs", 20)), 100)
        params["max_epochs"] = min(int(params.get("max_epochs", 50)), 100)

        stream_fn = STAGED_ALGORITHMS.get(algorithm)
        if stream_fn:
            # Keep the legacy WebSocket contract while using the same measured
            # estimator implementation as the browser's local playback route.
            playback_algorithm = "logistic-regression" if algorithm == "sgd" else algorithm
            playback_params = dict(params)
            if algorithm == "sgd":
                playback_params["n_epochs"] = params["n_epochs"]
            if algorithm == "mlp":
                playback_params["hidden_layer_sizes"] = min(
                    int(params.get("hidden_layer_sizes", 100)), 100
                )
            X, y = await asyncio.to_thread(
                generate_dataset, dataset_name, n_samples=n_samples, noise=noise
            )
            frames = iter_training_playground_frames(
                playback_algorithm, X, y, playback_params, resolution
            )
            n_estimators = int(params.get("n_estimators", 50))
            ensemble_step = max(1, n_estimators // 25)
            total_steps = (
                len(range(1, n_estimators + 1, ensemble_step))
                if algorithm in {"adaboost", "gradient-boosting", "random-forest"}
                else int(params.get("n_epochs", 20)) if algorithm == "sgd"
                else int(params.get("max_epochs", 50)) if algorithm == "mlp"
                else int(params.get("max_depth", 10)) if algorithm == "decision-tree"
                else min(int(params.get("max_k", 15)), n_samples)
            )
            for step, frame in enumerate(frames, start=1):
                await websocket.send_json({
                    "type": "frame", "step": step, "total_steps": total_steps,
                    "grid": frame["grid"], "grid_kind": frame["grid_kind"],
                    "class_count": frame["class_count"],
                })
                await asyncio.sleep(0.1)
            else:
                await websocket.send_json({"type": "done"})
        else:
            await websocket.send_json({
                "type": "error",
                "message": f"Streaming not available for {algorithm}. Available: {list(STAGED_ALGORITHMS.keys())}"
            })
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.exception("WebSocket stream error")
        try:
            await websocket.send_json({"type": "error", "message": "An error occurred during computation"})
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


def _extract_tree_structure(model, feature_names: list[str]) -> dict:
    return extract_shared_tree_structure(model, feature_names)


@router.websocket("/ws/tree-build")
async def stream_tree_build(websocket: WebSocket):
    from ..algorithms.datasets import generate_dataset
    from ..datasets.registry import DatasetRegistry

    await websocket.accept()
    try:
        data = await websocket.receive_json()
        if not isinstance(data, dict):
            await websocket.send_json({"type": "error", "message": "Invalid message format"})
            return

        dataset_name = data.get("dataset_name", "blobs")
        max_depth = min(int(data.get("max_depth", 5)), 15)
        noise = float(data.get("noise", 0.5))
        n_samples = min(int(data.get("n_samples", 300)), 5000)
        params = data.get("hyperparameters", {})

        X, y = await asyncio.to_thread(generate_dataset, dataset_name, n_samples=n_samples, noise=noise)

        feature_names = [f"Feature {i+1}" for i in range(X.shape[1])]
        if DatasetRegistry.exists(dataset_name):
            entry = DatasetRegistry.get(dataset_name)
            feature_names = entry.feature_names

        resolution = min(int(data.get("resolution", 80)), 100)
        frames = iter_training_playground_frames(
            "decision-tree", X, y, {"max_depth": max_depth}, resolution, feature_names
        )
        while True:
            frame = await asyncio.to_thread(next, frames, None)
            if frame is None:
                break
            await websocket.send_json({
                "type": "step",
                "depth": frame["depth"],
                "max_depth": max_depth,
                "tree": frame["tree"],
                "grid": frame["grid"],
                "grid_bounds": frame["grid_bounds"],
                "metrics": {
                    "train_accuracy": frame["train_accuracy"],
                    "n_leaves": frame["n_leaves"],
                    "n_nodes": frame["n_nodes"],
                },
            })
            await asyncio.sleep(0.3)

        await websocket.send_json({"type": "done"})
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.exception("WebSocket tree-build error")
        try:
            await websocket.send_json({"type": "error", "message": "An error occurred during tree construction"})
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass
