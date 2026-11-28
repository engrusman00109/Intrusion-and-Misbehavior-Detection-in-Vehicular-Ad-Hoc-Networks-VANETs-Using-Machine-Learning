# Engineering & Research Execution Guidelines

## 1. Architectural Design Principles
- **Strict Separation of Concerns:** Each package (`config`, `data`, `preprocessing`, `models`, `evaluation`, `simulation`) encapsulates a single responsibility without cross-module leakage.
- **Polymorphic Composition:** All detectors inherit from `BaseMisbehaviorDetector` (`models/base.py`), allowing `ModelBenchmarkEvaluator` to train, checkpoint, calibrate, and benchmark heterogeneous models (tree ensembles and PyTorch deep networks) through a unified interface.
- **Zero-Redundancy Checkpointing:** Preprocessed splits (`preprocessed_datasets_cache.joblib`), trained models (`.joblib` / `.pt`), and out-of-sample probabilities (`eval_predictions_cache.joblib`) are automatically persisted to disk. Set `force_retrain=False` in `ProjectConfig` to skip re-training across sessions.

## 2. Reproducibility & Data Leakage Prevention
- **Deterministic Seeding:** `ProjectConfig.initialize_environment()` fixes seeds across Python `random`, `numpy`, and `torch` (CPU & CUDA).
- **Strict Train/Test Isolation:** `StandardScaler` and `SMOTETomek` resampling are fitted **exclusively** on the 80% stratified training split (`preprocessing/selector.py`), keeping the 20% test partition untouched.

## 3. Safety-Critical Threshold Calibration (< 1% FPR)
- Autonomous vehicular networks require ultra-low false alarm rates to prevent phantom emergency braking.
- `ModelBenchmarkEvaluator.calibrate_threshold_low_fpr()` computes the highest recall operating threshold $\tau$ on the ROC curve subject to $\text{FPR} \le 0.01$.

## 4. Extending the Framework with New Models
1. Create a new detector class in `models/` inheriting from `BaseMisbehaviorDetector`.
2. Implement `fit()`, `predict_proba()`, `save()`, and `load()`.
3. Register the new detector instance inside `VANETResearchPipeline.run()` in `main.py`.
