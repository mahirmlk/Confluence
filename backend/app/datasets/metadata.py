from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Literal, Optional
import numpy as np


@dataclass
class DatasetEntry:
    name: str
    display_name: str
    description: str
    story: str
    source: str
    family: str
    category: str
    target_column: Optional[str]
    n_rows: int
    n_features: int
    n_classes: Optional[int]
    feature_names: list[str]
    feature_types: list[str]
    missing_values: bool
    difficulty: str
    recommended_algorithms: list[str]
    tags: list[str]
    license: Optional[str]
    loader: Callable[..., tuple[np.ndarray, np.ndarray]]
    # The legacy `source` and `license` fields are catalog declarations only.
    # They remain unverified until linked to auditable upstream evidence.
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
    preprocessing: Optional[Callable] = None
