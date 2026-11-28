"""
Checkpoint-enabled model training, threshold calibration (<1% FPR), and evaluation module.
Composes BaseMisbehaviorDetector instances and persists checkpoints and benchmark tables.
"""

import os
import time
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from config.settings import ProjectConfig
from models.base import BaseMisbehaviorDetector


class ModelBenchmarkEvaluator:
    """Orchestrates checkpointed training, <1% FPR calibration, and cross-dataset evaluation."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    def calibrate_threshold_low_fpr(
        self, y_true: np.ndarray, y_prob: np.ndarray
    ) -> Tuple[float, float, float]:
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        valid_idx = np.where(fpr <= self.config.max_target_fpr)[0]
        if len(valid_idx) > 0:
            best_idx = valid_idx[np.argmax(tpr[valid_idx])]
            return float(thresholds[best_idx]), float(fpr[best_idx]), float(tpr[best_idx])
        return 0.5, float(fpr[0]), float(tpr[0])

    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        latency_ms: float,
        dataset_name: str,
        model_name: str,
    ) -> Dict[str, Any]:
        y_pred_default = (y_prob >= 0.5).astype(int)
        tau_cal, cal_fpr, cal_tpr = self.calibrate_threshold_low_fpr(y_true, y_prob)

        return {
            "Dataset": dataset_name,
            "Model": model_name,
            "Accuracy": accuracy_score(y_true, y_pred_default),
            "Precision": precision_score(y_true, y_pred_default, zero_division=0),
            "Recall": recall_score(y_true, y_pred_default, zero_division=0),
            "F1-Score": f1_score(y_true, y_pred_default, zero_division=0),
            "ROC-AUC": roc_auc_score(y_true, y_prob),
            "PR-AUC": average_precision_score(y_true, y_prob),
            "Calibrated Threshold": tau_cal,
            "Recall @ <1% FPR": cal_tpr,
            "Calibrated FPR": cal_fpr,
            "Latency (ms/pkt)": latency_ms,
            "y_true": y_true,
            "y_prob": y_prob,
        }

    def evaluate_dataset(
        self,
        data_bundle: Dict[str, Any],
        dataset_name: str,
        detectors: List[BaseMisbehaviorDetector],
    ) -> List[Dict[str, Any]]:
        safe_ds_name = dataset_name.replace(" ", "_").replace("(", "").replace(")", "")
        ds_ckpt_dir = os.path.join(self.config.checkpoint_dir, safe_ds_name)
        os.makedirs(ds_ckpt_dir, exist_ok=True)
        preds_cache_path = os.path.join(ds_ckpt_dir, "eval_predictions_cache.joblib")

        X_train, y_train = data_bundle["X_train_bal"], data_bundle["y_train_bal"]
        X_test, y_test = data_bundle["X_test"], data_bundle["y_test"]
        feats = data_bundle["selected_features"]

        print(f"
{'=' * 70}
 Benchmarking Dataset: {dataset_name}
{'=' * 70}")
        results: List[Dict[str, Any]] = []

        for detector in detectors:
            ext = ".pt" if "PK-TCAN" in detector.name else ".joblib"
            safe_model_name = (
                detector.name.lower()
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("-", "")
            )
            ckpt_path = os.path.join(ds_ckpt_dir, f"{safe_model_name}{ext}")

            if os.path.exists(ckpt_path) and not self.config.force_retrain:
                detector.load(ckpt_path)
                print(f"  [Loaded Checkpoint] {detector.name} -> {ckpt_path}")
            else:
                print(f"  [Training] {detector.name}...")
                detector.fit(X_train, y_train, feats)
                detector.save(ckpt_path)
                print(f"  [Saved Checkpoint]  {detector.name} -> {ckpt_path}")

            t0 = time.perf_counter()
            probs = detector.predict_proba(X_test)
            latency_ms = ((time.perf_counter() - t0) / len(X_test)) * 1000.0

            results.append(
                self.compute_metrics(y_test, probs, latency_ms, dataset_name, detector.name)
            )

        joblib.dump(results, preds_cache_path)
        return results

    def build_summary_table(self, all_results: List[Dict[str, Any]]) -> pd.DataFrame:
        summary_df = pd.DataFrame(
            [{k: v for k, v in r.items() if k not in ["y_true", "y_prob"]} for r in all_results]
        )
        summary_csv_path = os.path.join(
            self.config.results_dir, "Cross_Dataset_Model_Comparison.csv"
        )
        summary_df.to_csv(summary_csv_path, index=False)
        print(f"Saved comparison table to: {summary_csv_path}")
        return summary_df
