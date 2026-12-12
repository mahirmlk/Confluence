"""Compatibility re-exports for the extracted clustering implementation."""

from confluence_ml.algorithms.clustering import CLUSTERING_ALGORITHMS, fit_and_predict_clustering

__all__ = ["CLUSTERING_ALGORITHMS", "fit_and_predict_clustering"]
