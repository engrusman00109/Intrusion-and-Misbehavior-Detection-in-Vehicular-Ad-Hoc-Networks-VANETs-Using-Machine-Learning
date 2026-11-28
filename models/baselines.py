"""
Built-in gradient-boosted decision tree baseline detectors (XGBoost and LightGBM).
Implements BaseMisbehaviorDetector for seamless composition within the evaluation pipeline.
"""

from typing import List
import joblib
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from config.settings import ProjectConfig
from models.base import BaseMisbehaviorDetector


class XGBoostDetector(BaseMisbehaviorDetector):
    """Baseline Model 1: Extreme Gradient Boosting (XGBoost) classifier."""

    def __init__(self, config: ProjectConfig) -> None:
        super().__init__(name="XGBoost (Baseline 1)")
        self.config = config
        self.model = xgb.XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=self.config.seed,
            n_jobs=-1,
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, feature_names: List[str]) -> None:
        self.model.fit(X_train, y_train)

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X_test)[:, 1]

    def save(self, filepath: str) -> None:
        joblib.dump(self.model, filepath)

    def load(self, filepath: str) -> None:
        self.model = joblib.load(filepath)


class LightGBMDetector(BaseMisbehaviorDetector):
    """Baseline Model 2: Light Gradient Boosting Machine (LightGBM) classifier."""

    def __init__(self, config: ProjectConfig) -> None:
        super().__init__(name="LightGBM (Baseline 2)")
        self.config = config
        self.model = lgb.LGBMClassifier(
            n_estimators=250,
            max_depth=7,
            num_leaves=31,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=self.config.seed,
            n_jobs=-1,
            verbose=-1,
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, feature_names: List[str]) -> None:
        self.model.fit(X_train, y_train)

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X_test)[:, 1]

    def save(self, filepath: str) -> None:
        joblib.dump(self.model, filepath)

    def load(self, filepath: str) -> None:
        self.model = joblib.load(filepath)
