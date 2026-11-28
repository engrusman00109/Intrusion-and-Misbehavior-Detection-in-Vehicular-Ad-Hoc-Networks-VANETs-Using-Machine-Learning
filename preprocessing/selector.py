"""
Leakage-free preprocessing, class imbalance handling, and feature ranking module.
Applies StandardScaler and SMOTE-Tomek strictly inside training splits, followed by
combined ANOVA F-test and Mutual Information feature selection.
"""

import os
from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from config.settings import ProjectConfig


class LeakageFreePreprocessor:
    """Handles stratified splitting, SMOTE-Tomek resampling, and hybrid feature ranking."""

    JSON_DROP_COLS: List[str] = [
        "type",
        "rcvTime",
        "sendTime",
        "sender",
        "senderPseudo",
        "messageID",
        "scenario",
        "attack_code",
        "source_file",
        "target",
    ]
    CSV_DROP_COLS: List[str] = ["type", "rcvTime", "attack", "attack_type", "target"]

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.cache_path = os.path.join(
            self.config.checkpoint_dir, "preprocessed_datasets_cache.joblib"
        )

    def prepare_dataset(
        self, df: pd.DataFrame, drop_cols: List[str], top_k: int
    ) -> Dict[str, Any]:
        """Executes stratified train/test splitting, SMOTE-Tomek balancing, and ANOVA/MI selection."""
        feature_cols = [c for c in df.columns if c not in drop_cols]
        X = df[feature_cols].fillna(0.0).copy()
        y = df["target"].values

        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            stratify=y,
            random_state=self.config.seed,
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_raw)
        X_test_scaled = scaler.transform(X_test_raw)

        smt = SMOTETomek(random_state=self.config.seed, n_jobs=-1)
        X_train_bal, y_train_bal = smt.fit_resample(X_train_scaled, y_train)

        f_vals, _ = f_classif(X_train_bal, y_train_bal)
        f_vals = np.nan_to_num(f_vals, nan=0.0)

        sub_n = min(self.config.mi_subsample_limit, len(X_train_bal))
        rng = np.random.RandomState(self.config.seed)
        sub_idx = rng.choice(len(X_train_bal), size=sub_n, replace=False)
        mi_vals = mutual_info_classif(
            X_train_bal[sub_idx], y_train_bal[sub_idx], random_state=self.config.seed
        )

        rank_df = pd.DataFrame(
            {"Feature": feature_cols, "ANOVA_F": f_vals, "Mutual_Info": mi_vals}
        )
        rank_df["Combined_Score"] = 0.5 * (
            rank_df["ANOVA_F"] / (rank_df["ANOVA_F"].max() + 1e-9)
        ) + 0.5 * (rank_df["Mutual_Info"] / (rank_df["Mutual_Info"].max() + 1e-9))
        rank_df.sort_values(by="Combined_Score", ascending=False, inplace=True)
        rank_df.reset_index(drop=True, inplace=True)

        selected_feats = rank_df["Feature"].head(top_k).tolist()
        selected_idx = [feature_cols.index(f) for f in selected_feats]

        return {
            "X_train_bal": X_train_bal[:, selected_idx],
            "y_train_bal": y_train_bal,
            "X_test": X_test_scaled[:, selected_idx],
            "y_test": y_test,
            "selected_features": selected_feats,
            "ranking_df": rank_df,
        }

    def load_or_prepare_all(
        self, df_json_feat: pd.DataFrame, df_csv_feat: pd.DataFrame
    ) -> Dict[str, Dict[str, Any]]:
        """Loads preprocessed dataset bundles from disk cache if available; otherwise computes and caches them."""
        if os.path.exists(self.cache_path) and not self.config.force_retrain:
            print(f"[Cache Loaded] Preprocessed datasets loaded from: {self.cache_path}")
            return joblib.load(self.cache_path)

        data_json = self.prepare_dataset(
            df_json_feat, self.JSON_DROP_COLS, top_k=self.config.top_k_json
        )
        data_csv = self.prepare_dataset(
            df_csv_feat, self.CSV_DROP_COLS, top_k=self.config.top_k_csv
        )
        bundle = {"json": data_json, "csv": data_csv}
        joblib.dump(bundle, self.cache_path, compress=3)
        print(f"[Cache Saved] Preprocessed datasets cached to: {self.cache_path}")
        return bundle
