import numpy as np
from pydantic import BaseModel, Field, FiniteFloat
from typing import Literal, Optional


class DatasetSample(BaseModel):
    X: list[list[float]]
    y: list[float]


class PredictionRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    resolution: int = Field(default=100, ge=1, le=200)
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=10, le=5000)
    session_id: Optional[str] = None


class PredictionResponse(BaseModel):
    grid: list[list[float]]
    contour_lines: list[list[list[float]]]
    points: DatasetSample
    algorithm: str
    cache_hit: bool
    grid_bounds: dict
    viz_metadata: Optional[dict] = None


class MetricsRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=10, le=5000)
    session_id: Optional[str] = None


class ClassificationMetrics(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]
    roc_curve: dict
    log_loss: Optional[float] = None


class RegressionRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    resolution: int = Field(default=100, ge=1, le=200)
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=10, le=5000)
    session_id: Optional[str] = None


class RegressionResponse(BaseModel):
    grid: list[list[float]]
    uncertainty_grid: Optional[list[list[float]]] = None
    points: DatasetSample
    algorithm: str
    cache_hit: bool
    grid_bounds: dict
    viz_metadata: Optional[dict] = None


class ClusteringRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    resolution: int = Field(default=100, ge=1, le=200)
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=10, le=5000)
    session_id: Optional[str] = None


class ClusteringResponse(BaseModel):
    label_grid: list[list[float]]
    points: DatasetSample
    algorithm: str
    metrics: dict
    cache_hit: bool
    grid_bounds: dict
    viz_metadata: Optional[dict] = None


class DimReductionRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    n_components: int = Field(default=2, ge=2, le=3)
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=10, le=5000)
    session_id: Optional[str] = None


class DimReductionResponse(BaseModel):
    embedding: list[list[float]]
    points: DatasetSample
    algorithm: str
    info: dict
    cache_hit: bool


class HealthResponse(BaseModel):
    status: str
    version: str
    uptime: float


class PresenceHeartbeatRequest(BaseModel):
    visitor_id: str = Field(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")
    path: Optional[str] = Field(default=None, max_length=200)
    is_new_visit: bool = False


class PresenceLiveResponse(BaseModel):
    active_visitors: int
    total_visitors: int = 0
    unique_visitors: int = 0


class DatasetInfo(BaseModel):
    name: str
    description: str


class DatasetListResponse(BaseModel):
    datasets: list[DatasetInfo]


class AlgorithmInfo(BaseModel):
    name: str
    description: str
    tag: str


class AlgorithmListResponse(BaseModel):
    algorithms: list[AlgorithmInfo]


class RegressionMetricsRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=10, le=5000)


class RegressionMetricsResponse(BaseModel):
    r2: float
    mse: float
    rmse: float
    mae: float
    residuals: list[float]
    predicted: list[float]
    actual: list[float]


class ClusteringElbowRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    k_min: int = Field(default=2, ge=2, le=5)
    k_max: int = Field(default=10, ge=3, le=15)
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=10, le=5000)


class ClusteringElbowResponse(BaseModel):
    k_values: list[int]
    inertias: list[float]
    silhouettes: list[float]


class CrossValidationRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    n_folds: int = Field(default=5, ge=3, le=10)
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=10, le=5000)


class FoldResult(BaseModel):
    fold: int
    accuracy: float
    grid: list[list[float]]
    contour_lines: list[list[list[float]]]
    grid_bounds: dict


class CrossValidationResponse(BaseModel):
    folds: list[FoldResult]
    mean_accuracy: float
    std_accuracy: float


class CoefficientRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=10, le=5000)


class CoefficientResponse(BaseModel):
    coefficients: list[float]
    intercept: float
    feature_names: list[str]
    model_type: str


class LearningCurveRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=10, le=5000)


class LearningCurveResponse(BaseModel):
    train_sizes: list[int]
    train_scores: list[float]
    validation_scores: list[float]


class SensitivityRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    param1: str = Field(min_length=1, max_length=50)
    param1_range: list[FiniteFloat] = Field(min_length=1, max_length=15)
    param2: str = Field(min_length=1, max_length=50)
    param2_range: list[FiniteFloat] = Field(min_length=1, max_length=15)
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=10, le=5000)


class SensitivityResponse(BaseModel):
    param1_values: list[float]
    param2_values: list[float]
    accuracy_grid: list[list[float | None]]
    error_grid: list[list[str | None]] = Field(default_factory=list)


class DecisionPathRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    point: list[float]
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=10, le=5000)


class DecisionPathResponse(BaseModel):
    path: list[str]
    prediction: int
    model_type: str


# --- V2 Dataset Schemas ---

class DatasetMetadataV2(BaseModel):
    name: str
    display_name: str
    description: str
    story: str
    source: str
    family: str
    category: str
    target_column: Optional[str] = None
    n_rows: int
    n_features: int
    n_classes: Optional[int] = None
    feature_names: list[str]
    feature_types: list[str]
    missing_values: bool
    difficulty: str
    recommended_algorithms: list[str]
    tags: list[str]
    license: Optional[str] = None
    provenance_status: Literal["unverified", "verified", "restricted", "not-applicable"] = "unverified"
    source_url: Optional[str] = None
    publisher: Optional[str] = None
    source_version: Optional[str] = None
    retrieved_at: Optional[str] = None
    license_url: Optional[str] = None
    attribution: Optional[str] = None
    source_sha256: Optional[str] = None
    derived_sha256: Optional[str] = None
    preprocessing_notes: Optional[str] = None


class DatasetListV2Response(BaseModel):
    datasets: list[DatasetMetadataV2]
    total: int


class DatasetDetailV2Response(BaseModel):
    metadata: DatasetMetadataV2
    sample: list[list[str]]


class GeneratorRequest(BaseModel):
    generator: str = Field(min_length=1, max_length=50)
    n_samples: int = Field(default=300, ge=10, le=5000)
    noise: float = Field(default=0.5, ge=0, le=5)
    n_classes: int = Field(default=2, ge=2, le=5)
    custom_params: dict = Field(default={}, max_length=20)


class GeneratorResponse(BaseModel):
    X: list[list[float]]
    y: list[float]
    generator: str
    n_samples: int
    n_classes: int


# --- Explain Schemas ---

class ExplainPredictionRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    point: list[float]
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=10, le=5000)


class ExplainPredictionResponse(BaseModel):
    prediction: int
    probabilities: list[float]
    explanation: dict


class ExplainMetricRequest(BaseModel):
    metric: str = Field(min_length=1, max_length=50)
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=10, le=5000)


class ExplainMetricResponse(BaseModel):
    metric: str
    explanation: dict


class PermutationImportanceRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=12, le=1000)
    scoring: Literal["accuracy", "balanced_accuracy", "f1_macro"] = "accuracy"
    n_repeats: int = Field(default=5, ge=2, le=10)
    random_state: int = Field(default=42, ge=0, le=2**32 - 1)


class PermutationImportanceFeature(BaseModel):
    feature: str
    feature_index: int
    importance_mean: float
    importance_repeat_std: float
    importance_repeats: list[float]


class PermutationImportanceResponse(BaseModel):
    scoring: str
    baseline_score: float
    n_repeats: int
    random_state: int
    test_fraction: float
    split: str
    n_train: int
    n_test: int
    features: list[PermutationImportanceFeature]
    repeat_std_note: str
    limitations: list[str]


class LearningTipRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    element: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    value: Optional[float] = None


class LearningTipResponse(BaseModel):
    tip: str
    element: str
    algorithm: str


class TreeBuildRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default={}, max_length=20)
    max_depth: int = Field(default=5, ge=1, le=15)
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=10, le=5000)


# --- Evaluation and Model Autopsy Schemas ---

class AutopsyRequest(BaseModel):
    algorithm: str = Field(min_length=1, max_length=50)
    dataset_name: str = Field(min_length=1, max_length=50)
    hyperparameters: dict = Field(default_factory=dict, max_length=20)
    noise: float = Field(default=0.5, ge=0, le=5)
    n_samples: int = Field(default=300, ge=10, le=1000)
    test_fraction: float = Field(default=0.25, ge=0.1, le=0.5)
    random_state: int = Field(default=42, ge=0, le=2**32 - 1)
    max_cases: int = Field(default=10, ge=1, le=20)
    neighbor_count: int = Field(default=3, ge=1, le=10)


class AutopsyProbability(BaseModel):
    class_label: int
    probability: float


class AutopsyFeatureValue(BaseModel):
    name: str
    value: float
    train_min: float
    train_max: float
    inside_train_range: bool


class AutopsyNeighborFeature(BaseModel):
    name: str
    value: float


class AutopsyNeighbor(BaseModel):
    sample_id: int
    label: int
    distance: float
    features: list[AutopsyNeighborFeature]


class AutopsyEvidence(BaseModel):
    kind: str
    title: str
    items: list[str]
    note: str


class AutopsyObservation(BaseModel):
    label: str
    detail: str


class AutopsyHypothesis(BaseModel):
    statement: str
    basis: str
    evidence: list[str]
    status: Literal["possible explanation"]


class AutopsyProposedTest(BaseModel):
    id: str
    description: str
    parameter: str
    baseline_value: float | int
    candidate_value: float | int
    candidate_hyperparameters: dict
    rationale: str
    limitations: list[str]


class AutopsyFailure(BaseModel):
    sample_id: int
    features: list[AutopsyFeatureValue]
    expected_class: int
    predicted_class: int
    predicted_probability: Optional[float] = None
    true_class_probability: Optional[float] = None
    margin: Optional[float] = None
    probabilities: list[AutopsyProbability]
    neighbors: list[AutopsyNeighbor]
    neighbor_distance_space: str
    evidence: list[AutopsyEvidence]
    observations: list[AutopsyObservation]
    hypotheses: list[AutopsyHypothesis]
    proposed_test: Optional[AutopsyProposedTest] = None
    proposed_test_unavailable_reason: Optional[str] = None


class AutopsyPerClassMetric(BaseModel):
    class_label: int
    precision: float
    recall: float
    f1: float
    support: int


class AutopsyMetrics(BaseModel):
    accuracy: float
    balanced_accuracy: float
    errors: int
    total: int
    per_class: list[AutopsyPerClassMetric]
    confusion_matrix: list[list[int]]


class AutopsyCase(BaseModel):
    sample_id: int
    expected_class: int
    predicted_class: int
    probabilities: Optional[list[AutopsyProbability]] = Field(default=None, max_length=8)


class AutopsyProvenance(BaseModel):
    engine: str
    model_class: str
    python_version: str
    numpy_version: str
    scikit_learn_version: str
    computed_at: str


class AutopsyConfig(BaseModel):
    algorithm: str
    dataset_name: str
    hyperparameters: dict
    effective_hyperparameters: dict
    noise: float
    n_samples: int
    requested_n_samples: int
    test_fraction: float
    random_state: int


class AutopsySplit(BaseModel):
    strategy: str
    train_size: int
    test_size: int
    train_sample_ids: list[int] = Field(max_length=1_000)
    holdout_sample_ids: list[int] = Field(max_length=500)
    test_fraction: float
    random_state: int
    note: str


class AutopsyResponse(BaseModel):
    schema_version: int
    provenance: AutopsyProvenance
    config: AutopsyConfig
    split: AutopsySplit
    feature_names: list[str]
    metrics: AutopsyMetrics
    cases: list[AutopsyCase] = Field(max_length=500)
    failures: list[AutopsyFailure]
    failure_count: int
    returned_failure_count: int
    truncated: bool
    limitations: list[str]
