"""Evaluation Studio endpoints.

The first slice exposes a held-out classification autopsy. Scientific
computation lives in ``app.algorithms.autopsy`` so a browser worker can reuse
it later without depending on FastAPI.
"""

import asyncio

from fastapi import APIRouter

from ..algorithms.autopsy import build_failure_autopsy
from ..algorithms.classification import CLASSIFICATION_ALGORITHMS
from ..algorithms.datasets import generate_dataset
from ..algorithms.sanitize import sanitize_params
from ..models.schemas import AutopsyRequest, AutopsyResponse

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])

# Keep the first bounded endpoint to estimators with predictable one-fit cost.
# GP classification grows cubically and the MLP builder has a fixed high
# iteration ceiling; both are better served by a later job-style adapter.
AUTOPSY_EXCLUDED_ALGORITHMS = frozenset({"gp-classifier", "mlp"})
AUTOPSY_ALGORITHMS = frozenset(CLASSIFICATION_ALGORITHMS) - AUTOPSY_EXCLUDED_ALGORITHMS


def _get_feature_names(dataset_name: str, n_features: int) -> list[str]:
    from ..datasets.loaders import register_all_datasets
    from ..datasets.registry import DatasetRegistry

    if not DatasetRegistry.names():
        register_all_datasets()

    if DatasetRegistry.exists(dataset_name):
        names = DatasetRegistry.get(dataset_name).feature_names
        if len(names) == n_features:
            return list(names)
    return [f"Feature {index + 1}" for index in range(n_features)]


@router.post("/autopsy", response_model=AutopsyResponse)
async def model_autopsy(request: AutopsyRequest):
    """Fit on a stratified training split and inspect only held-out failures."""
    if request.algorithm not in AUTOPSY_ALGORITHMS:
        raise ValueError(
            "Model autopsy is unavailable for this algorithm; choose a supported "
            "classification estimator"
        )

    X, y = await asyncio.to_thread(
        generate_dataset,
        request.dataset_name,
        n_samples=request.n_samples,
        noise=request.noise,
    )
    feature_names = _get_feature_names(request.dataset_name, X.shape[1])
    hyperparameters = sanitize_params(request.hyperparameters)
    estimator = CLASSIFICATION_ALGORITHMS[request.algorithm](hyperparameters)

    result = await asyncio.to_thread(
        build_failure_autopsy,
        estimator,
        X,
        y,
        feature_names,
        algorithm=request.algorithm,
        hyperparameters=hyperparameters,
        dataset_name=request.dataset_name,
        noise=request.noise,
        n_samples=len(X),
        requested_n_samples=request.n_samples,
        test_fraction=request.test_fraction,
        random_state=request.random_state,
        max_cases=request.max_cases,
        neighbor_count=request.neighbor_count,
        engine="FastAPI server computation",
    )
    return AutopsyResponse(**result)
