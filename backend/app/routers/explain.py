import asyncio
import numpy as np
from fastapi import APIRouter
from ..models.schemas import (
    ExplainPredictionRequest, ExplainPredictionResponse,
    ExplainMetricRequest, ExplainMetricResponse,
    LearningTipRequest, LearningTipResponse,
    PermutationImportanceRequest, PermutationImportanceResponse,
)
from ..algorithms.datasets import generate_dataset
from ..algorithms.classification import CLASSIFICATION_ALGORITHMS
from ..algorithms.regression import REGRESSION_ALGORITHMS
from ..algorithms.explainers import PredictionExplainer, LearningMode, MetricExplainer
from ..algorithms.metrics import compute_classification_metrics
from confluence_ml.algorithms.permutation import held_out_permutation_importance
from confluence_ml.algorithms.classification import AUTOPSY_CLASSIFIER_NAMES
from confluence_ml.algorithms.prediction_explanation import compute_classification_prediction_explanation_from_data

router = APIRouter(prefix="/api/explain", tags=["explain"])

FEATURE_NAMES_2D = ["Feature 1", "Feature 2"]
PERMUTATION_ALLOWED_ALGORITHMS = frozenset(CLASSIFICATION_ALGORITHMS) - {
    # The current GP and MLP builders have comparatively high, fixed training
    # ceilings. Keep this first bounded endpoint to estimators with predictable
    # compute under the sample/repeat limits.
    "gp-classifier",
    "mlp",
}


def _get_feature_names(dataset_name: str, n_features: int) -> list[str]:
    from ..datasets.registry import DatasetRegistry
    if DatasetRegistry.exists(dataset_name):
        entry = DatasetRegistry.get(dataset_name)
        return entry.feature_names
    return [f"Feature {i+1}" for i in range(n_features)]


@router.post("/prediction", response_model=ExplainPredictionResponse)
async def explain_prediction(request: ExplainPredictionRequest):
    X, y = await asyncio.to_thread(
        generate_dataset, request.dataset_name,
        n_samples=request.n_samples, noise=request.noise
    )

    feature_names = _get_feature_names(request.dataset_name, X.shape[1])
    point = np.array(request.point)

    if request.algorithm in AUTOPSY_CLASSIFIER_NAMES:
        result = await asyncio.to_thread(
            compute_classification_prediction_explanation_from_data,
            request.algorithm,
            request.hyperparameters,
            X,
            y,
            point,
            feature_names,
        )
        return ExplainPredictionResponse(**result)

    if request.algorithm in CLASSIFICATION_ALGORITHMS:
        model = CLASSIFICATION_ALGORITHMS[request.algorithm](request.hyperparameters)
    elif request.algorithm in REGRESSION_ALGORITHMS:
        model = REGRESSION_ALGORITHMS[request.algorithm](request.hyperparameters)
    else:
        raise ValueError(f"Unknown algorithm: {request.algorithm}")

    model.fit(X, y)
    result = PredictionExplainer.explain(
        model, point, feature_names,
        X_train=X, y_train=y
    )
    return ExplainPredictionResponse(**result)


@router.post("/metric", response_model=ExplainMetricResponse)
async def explain_metric(request: ExplainMetricRequest):
    X, y = await asyncio.to_thread(
        generate_dataset, request.dataset_name,
        n_samples=request.n_samples, noise=request.noise
    )

    if request.algorithm in CLASSIFICATION_ALGORITHMS:
        model = CLASSIFICATION_ALGORITHMS[request.algorithm](request.hyperparameters)
    else:
        raise ValueError(f"Only classification algorithms supported for metric explanation")

    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    _, class_counts = np.unique(y, return_counts=True)
    n_splits = min(5, int(class_counts.min()))
    if n_splits < 2:
        raise ValueError("Metric explanations require at least two samples per class for held-out cross-validation")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_pred = await asyncio.to_thread(cross_val_predict, model, X, y, cv=cv, method="predict")

    y_true = y.astype(int)
    y_pred = y_pred.astype(int)

    metric = request.metric.lower()
    if metric in ("accuracy", "precision", "recall", "f1"):
        explanation = MetricExplainer.explain(metric, y_true=y_true, y_pred=y_pred)
    elif metric == "confusion_matrix":
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_true, y_pred).tolist()
        explanation = MetricExplainer.explain("confusion_matrix", cm=cm)
    else:
        explanation = {"error": f"Metric '{metric}' not supported yet."}

    return ExplainMetricResponse(metric=request.metric, explanation=explanation)


@router.post("/learning-tip", response_model=LearningTipResponse)
async def get_learning_tip(request: LearningTipRequest):
    if request.element == "boundary":
        tip = LearningMode.explain_boundary(request.algorithm, request.hyperparameters)
    elif request.element == "hyperparameter":
        param_name = request.hyperparameters.get("_param", "unknown")
        value = request.value if request.value is not None else 0
        tip = LearningMode.explain_hyperparameter(request.algorithm, param_name, value)
    else:
        tip = f"Hover over visual elements to learn how {request.algorithm} works."

    return LearningTipResponse(tip=tip, element=request.element, algorithm=request.algorithm)


@router.post("/permutation-importance", response_model=PermutationImportanceResponse)
async def explain_permutation_importance(request: PermutationImportanceRequest):
    """Measure held-out score decrease after independently shuffling features."""
    if request.algorithm not in PERMUTATION_ALLOWED_ALGORITHMS:
        raise ValueError(
            "Permutation importance is unavailable for this algorithm; choose a supported classification estimator"
        )

    X, y = await asyncio.to_thread(
        generate_dataset,
        request.dataset_name,
        n_samples=request.n_samples,
        noise=request.noise,
    )
    feature_names = _get_feature_names(request.dataset_name, X.shape[1])
    estimator = CLASSIFICATION_ALGORITHMS[request.algorithm](request.hyperparameters)
    result = await asyncio.to_thread(
        held_out_permutation_importance,
        estimator,
        X,
        y,
        feature_names,
        scoring=request.scoring,
        n_repeats=request.n_repeats,
        random_state=request.random_state,
    )
    return PermutationImportanceResponse(**result)
