"""
Abstract base interface for VANET misbehavior detectors.
Enforces a unified contract (fit, predict_proba, save, load) across tree ensembles and neural models.
"""

from abc import ABC, abstractmethod
from typing import List
import numpy as np


class BaseMisbehaviorDetector(ABC):
    """Abstract interface defining standard lifecycle methods for all detectors."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def fit(self, X_train: np.ndarray, y_train: np.ndarray, feature_names: List[str]) -> None:
        """Trains the detector on balanced feature matrices."""

    @abstractmethod
    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        """Returns predicted misbehavior probabilities in [0, 1] for test samples."""

    @abstractmethod
    def save(self, filepath: str) -> None:
        """Persists trained model weights and metadata to disk."""

    @abstractmethod
    def load(self, filepath: str) -> None:
        """Restores trained model weights and metadata from disk."""
