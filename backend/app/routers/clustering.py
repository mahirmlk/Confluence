import asyncio
import logging
import numpy as np
from fastapi import APIRouter
from ..models.schemas import ClusteringRequest, ClusteringResponse, DatasetSample, DatasetListResponse, ClusteringElbowRequest, ClusteringElbowResponse
from ..algorithms.datasets import generate_dataset
from ..algorithms.clustering import CLUSTERING_ALGORITHMS, fit_and_predict_clustering
from confluence_ml.algorithms.clustering import prepare_clustering_visualization_features
from ..grid import generate_meshgrid, compute_grid_bounds

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/clustering", tags=["clustering"])


@router.post("/predict", response_model=ClusteringResponse)
async def predict_clustering(request: ClusteringRequest):
    if request.algorithm not in CLUSTERING_ALGORITHMS:
        raise ValueError(f"Unknown clustering algorithm: '{request.algorithm}'. Available: {list(CLUSTERING_ALGORITHMS.keys())}")

    X, y = await asyncio.to_thread(generate_dataset, request.dataset_name, n_samples=request.n_samples, noise=request.noise)

    # Keep the FastAPI compatibility route on the same extracted display transform
    # that the browser worker uses; all scaling happens before the 2D fit.
    X_2d, metadata = prepare_clustering_visualization_features(X)

    # Add class names
    from ..pipeline import DATASET_CLASS_NAMES
    metadata["class_names"] = DATASET_CLASS_NAMES.get(request.dataset_name, [])

    bounds = compute_grid_bounds(X_2d)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), request.resolution)

    label_grid, metrics = await asyncio.to_thread(
        fit_and_predict_clustering,
        request.algorithm, request.hyperparameters, X_2d, xx, yy
    )

    return ClusteringResponse(
        label_grid=label_grid.tolist(),
        points=DatasetSample(X=X_2d.tolist(), y=y.tolist()),
        algorithm=request.algorithm,
        metrics=metrics,
        cache_hit=False,
        grid_bounds={"x_min": float(bounds[0]), "x_max": float(bounds[1]), "y_min": float(bounds[2]), "y_max": float(bounds[3])},
        viz_metadata=metadata,
    )


@router.get("/datasets", response_model=DatasetListResponse)
async def list_datasets():
    return {
        "datasets": [
            {"name": "blobs", "description": "Gaussian blobs"},
            {"name": "moons", "description": "Interleaving half circles"},
            {"name": "circles", "description": "Concentric circles"},
            {"name": "spirals", "description": "Spiral patterns"},
            {"name": "xor", "description": "XOR distribution"},
            {"name": "iris", "description": "Fisher's Iris (petal length/width)"},
            {"name": "wine", "description": "Wine dataset (alcohol/proline)"},
            {"name": "breast-cancer", "description": "Breast Cancer (radius/texture)"},
        ]
    }


@router.post("/elbow", response_model=ClusteringElbowResponse)
async def clustering_elbow(request: ClusteringElbowRequest):
    from confluence_ml.algorithms.clustering import compute_clustering_elbow

    X, _ = await asyncio.to_thread(
        generate_dataset, request.dataset_name,
        n_samples=request.n_samples, noise=request.noise
    )

    result = await asyncio.to_thread(compute_clustering_elbow, X, request.k_min, request.k_max)
    return ClusteringElbowResponse(**result)
