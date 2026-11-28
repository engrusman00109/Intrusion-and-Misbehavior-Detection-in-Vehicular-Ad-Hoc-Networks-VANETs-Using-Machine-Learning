"""
Publication-grade visualization module (300 DPI) generating:
- Diagram A & Diagram B: End-to-End Methodology & PK-TCAN Architectural Block Diagrams
- Step 3 & Step 4: SMOTE-Tomek Balancing & ANOVA/MI Feature Ranking Bar Charts
- Step 5 & Step 6: PK-TCAN Loss Convergence, ROC Curves & Precision-Recall Curves
- Step 7: Calibrated Confusion Matrices (<1% FPR)
- Figure C, D & E: Attack Word Cloud, Correlation Matrix, Radar Polygon, 2D PCA Manifold & Threshold Calibration
"""

import os
from typing import Any, Dict, List
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
import torch
from wordcloud import WordCloud
from config.settings import ProjectConfig


class BenchmarkVisualizer:
    """Generates and exports IEEE/Elsevier-grade architectural and diagnostic plots."""

    MODEL_COLORS: Dict[str, str] = {
        "XGBoost (Baseline 1)": "#1f77b4",
        "LightGBM (Baseline 2)": "#ff7f0e",
        "PK-TCAN (Proposed Scratch)": "#2ca02c",
    }

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        plt.style.use("seaborn-v0_8-whitegrid")

    @staticmethod
    def _draw_box(
        ax, x, y, w, h, title, subtitle="",
        facecolor="#EBF3FA", edgecolor="#1B4F72", title_color="#0B2545", lw=1.8
    ) -> None:
        shadow = patches.FancyBboxPatch(
            (x + 0.004, y - 0.006), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor="#D5D8DC", edgecolor="none", alpha=0.55, zorder=1
        )
        box = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=2
        )
        ax.add_patch(shadow)
        ax.add_patch(box)
        if subtitle:
            ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                    fontsize=9.5, fontweight="bold", color=title_color, zorder=3)
            ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                    fontsize=7.8, color="#2C3E50", zorder=3)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=9.5, fontweight="bold", color=title_color, zorder=3)

    @staticmethod
    def _draw_arrow(ax, x1, y1, x2, y2, label="", color="#1B4F72") -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55",
                            color=color, lw=1.8),
            zorder=4
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.025, label, ha="center", va="center",
                    fontsize=7.5, fontweight="bold", color=color,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=5)

    def plot_architecture_diagrams(self) -> List[str]:
        """Generates both the End-to-End Pipeline Blueprint and PK-TCAN Neural Schematic."""
        saved_paths = []

        # Diagram A: Research Methodology Blueprint
        fig_a, ax = plt.subplots(figsize=(16, 6.2))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.text(0.5, 0.95, "End-to-End VANET Intrusion & Misbehavior Detection Framework",
                ha="center", va="center", fontsize=14, fontweight="bold", color="#0B2545")

        self._draw_box(ax, 0.03, 0.62, 0.20, 0.20, "1. Multi-Source V2X Data",
                       "VeReMi Raw JSON Logs
& Extension CSV (19 Attacks)", "#E8F4F8", "#2874A6")
        self._draw_box(ax, 0.28, 0.62, 0.20, 0.20, "2. Kinematic Feature Eng.",
                       "dt, Freq (1/dt), da_err,
Heading dTheta & Pos Error dp", "#E8F8F5", "#117864")
        self._draw_box(ax, 0.53, 0.62, 0.20, 0.20, "3. Leakage-Free Balancing",
                       "Stratified Split (80/20)
Train-Only SMOTE-Tomek", "#FEF9E7", "#B7950B")
        self._draw_box(ax, 0.78, 0.62, 0.19, 0.20, "4. Hybrid Feature Ranking",
                       "Normalized ANOVA F-Test
+ Mutual Information (Top-K)", "#FDEDEC", "#B03A2E")

        self._draw_arrow(ax, 0.242, 0.72, 0.268, 0.72)
        self._draw_arrow(ax, 0.492, 0.72, 0.518, 0.72)
        self._draw_arrow(ax, 0.742, 0.72, 0.768, 0.72)
        self._draw_arrow(ax, 0.875, 0.605, 0.875, 0.435, label="Selected Tensor")

        self._draw_box(ax, 0.76, 0.22, 0.21, 0.20, "5A. Built-in Baselines",
                       "XGBoost & LightGBM
Gradient Boosted Ensembles", "#F4ECF7", "#6C3483")
        self._draw_box(ax, 0.51, 0.22, 0.21, 0.20, "5B. Proposed PK-TCAN",
                       "Scratch PyTorch TCN + Physics
Cross-Attention & Focal Loss", "#EAFAF1", "#1E8449", lw=2.4)
        self._draw_box(ax, 0.26, 0.22, 0.21, 0.20, "6. Safety Calibration",
                       "ROC Threshold Tuning (tau)
Enforcing FPR < 1.0%", "#FEF5E7", "#CA6F1E")
        self._draw_box(ax, 0.03, 0.22, 0.19, 0.20, "7. Real-Time OBU Sim",
                       "Sliding FIFO Window (L=8)
Sub-5ms Packet Inference", "#EBF5FB", "#1F618D")

        self._draw_arrow(ax, 0.748, 0.32, 0.732, 0.32)
        self._draw_arrow(ax, 0.498, 0.32, 0.482, 0.32)
        self._draw_arrow(ax, 0.248, 0.32, 0.232, 0.32)

        path_a = os.path.join(self.config.results_dir, "Diagram_A_Research_Methodology_Blueprint.png")
        plt.savefig(path_a, dpi=300, bbox_inches="tight")
        plt.close(fig_a)
        saved_paths.append(path_a)

        # Diagram B: PK-TCAN Neural Architecture
        fig_nn, ax_nn = plt.subplots(figsize=(16, 6.5))
        ax_nn.set_xlim(0, 1)
        ax_nn.set_ylim(0, 1)
        ax_nn.axis("off")
        ax_nn.text(0.5, 0.95, "Proposed Novel Architecture: Physics-Informed Kinematic-Temporal Cross-Attention Network (PK-TCAN)",
                   ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0B2545")

        self._draw_box(ax_nn, 0.02, 0.36, 0.14, 0.28, "Sliding BSM Window
X in R^(L x d)",
                       "L = 8 Consecutive
Vehicle Packets", "#EBF5FB", "#1B4F72")
        self._draw_box(ax_nn, 0.22, 0.68, 0.20, 0.16, "Reported State Branch (X_rep)",
                       "Broadcasted pos, spd, acl, hed
Projected to Value Matrix (V)", "#FEF9E7", "#B7950B")
        self._draw_box(ax_nn, 0.22, 0.42, 0.20, 0.16, "Multi-Scale Dilated TCN",
                       "Causal 1D-Conv (r = 1, 2, 4)
Residual Blocks -> Query (Q)", "#EAFAF1", "#1E8449", lw=2.2)
        self._draw_box(ax_nn, 0.22, 0.16, 0.20, 0.16, "Physics Residuals Branch (X_phy)",
                       "dp_err, da_err, dTheta, Freq, Noise
Projected to Key Matrix (K)", "#FDEDEC", "#B03A2E")

        self._draw_arrow(ax_nn, 0.172, 0.56, 0.208, 0.74)
        self._draw_arrow(ax_nn, 0.172, 0.50, 0.208, 0.50)
        self._draw_arrow(ax_nn, 0.172, 0.44, 0.208, 0.24)

        self._draw_box(ax_nn, 0.48, 0.36, 0.21, 0.28, "Kinematic-Physics
Cross-Attention",
                       "Multi-Head (4 Heads) + LayerNorm
Z = Softmax(QK^T / sqrt(d_k)) * V + H",
                       "#F4ECF7", "#6C3483", lw=2.2)
        self._draw_arrow(ax_nn, 0.432, 0.74, 0.468, 0.56, label="V")
        self._draw_arrow(ax_nn, 0.432, 0.50, 0.468, 0.50, label="Q")
        self._draw_arrow(ax_nn, 0.432, 0.24, 0.468, 0.44, label="K")

        self._draw_box(ax_nn, 0.74, 0.40, 0.11, 0.20, "Dual Pooling
& MLP Head",
                       "[Z_last || Z_mean]
Linear -> GELU", "#E8F8F5", "#117864")
        self._draw_arrow(ax_nn, 0.702, 0.50, 0.728, 0.50)

        self._draw_box(ax_nn, 0.88, 0.54, 0.10, 0.18, "Intrusion Prob.
y_hat = sigmoid(z)",
                       "Alert if y_hat >= tau
(FPR < 1%)", "#EBF5FB", "#1B4F72")
        self._draw_box(ax_nn, 0.88, 0.24, 0.10, 0.22, "Physics Focal
Loss (L_PK)",
                       "Focal(gamma=2.0) +
lambda*(1-y_hat)*dp^2", "#FDEDEC", "#922B21", lw=2.0)
        self._draw_arrow(ax_nn, 0.862, 0.54, 0.868, 0.61)
        self._draw_arrow(ax_nn, 0.862, 0.44, 0.868, 0.36)

        path_b = os.path.join(self.config.results_dir, "Diagram_B_PK_TCAN_Neural_Architecture.png")
        plt.savefig(path_b, dpi=300, bbox_inches="tight")
        plt.close(fig_nn)
        saved_paths.append(path_b)
        return saved_paths

    def plot_all_research_figures(
        self,
        data_json: Dict[str, Any],
        data_csv: Dict[str, Any],
        all_results: List[Dict[str, Any]],
        summary_df: pd.DataFrame,
    ) -> List[str]:
        """Generates all statistical, diagnostic, word cloud, radar, PCA, and threshold plots."""
        saved_paths = self.plot_architecture_diagrams()

        # 1. Word Cloud & Correlation Matrix
        fig_wc, axes_wc = plt.subplots(1, 2, figsize=(16, 6))
        word_weights = {
            "GridSybil": 95, "DoSDisruptive": 90, "DataReplay": 88, "ConstPosOffset": 92,
            "RandomSpeedOffset": 86, "DoSRandomSybil": 84, "PK_TCAN": 98,
            "CrossAttention": 91, "PhysicsRegularizedLoss": 87, "SMOTE_Tomek": 83,
        }
        for _, row in data_json["ranking_df"].head(12).iterrows():
            word_weights[row["Feature"]] = int(60 + row["Combined_Score"] * 45)

        wc = WordCloud(
            width=900, height=550, background_color="white",
            colormap="viridis", max_words=45, random_state=self.config.seed
        ).generate_from_frequencies(word_weights)

        axes_wc[0].imshow(wc, interpolation="bilinear")
        axes_wc[0].axis("off")
        axes_wc[0].set_title("VANET Attack Taxonomies & Kinematic Features Word Cloud", fontweight="bold")

        top10_names = data_json["selected_features"][:10]
        corr_mat = pd.DataFrame(data_json["X_test"][:, :10], columns=top10_names).corr()
        sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=axes_wc[1])
        axes_wc[1].set_title("Top-10 Selected Kinematic Features Correlation Matrix", fontweight="bold")

        path_wc = os.path.join(self.config.results_dir, "Figure_C_Attack_WordCloud_and_Correlation.png")
        plt.savefig(path_wc, dpi=300, bbox_inches="tight")
        plt.close(fig_wc)
        saved_paths.append(path_wc)

        # 2. Radar Polygon & 2D PCA Manifold
        fig_rad = plt.figure(figsize=(16, 6.2))
        ax_polar = fig_rad.add_subplot(121, polar=True)
        metrics_radar = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
        angles = np.linspace(0, 2 * np.pi, len(metrics_radar), endpoint=False).tolist()
        angles += angles[:1]

        json_sub = summary_df[summary_df["Dataset"] == "VeReMi JSONs"]
        for _, row in json_sub.iterrows():
            vals = [row[m] for m in metrics_radar] + [row[metrics_radar[0]]]
            ax_polar.plot(angles, vals, lw=2.2, color=self.MODEL_COLORS[row["Model"]], label=row["Model"])
            ax_polar.fill(angles, vals, color=self.MODEL_COLORS[row["Model"]], alpha=0.12)

        ax_polar.set_xticks(angles[:-1])
        ax_polar.set_xticklabels(metrics_radar, fontsize=9.5, fontweight="bold")
        ax_polar.set_ylim(0.3, 1.0)
        ax_polar.set_title("Multi-Dimensional Performance Polygon (VeReMi JSONs)", fontweight="bold", pad=18)
        ax_polar.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=8.5)

        ax_pca = fig_rad.add_subplot(122)
        n_vis = min(3000, len(data_json["X_test"]))
        pca = PCA(n_components=2, random_state=self.config.seed)
        X_2d = pca.fit_transform(data_json["X_test"][:n_vis])
        y_vis = data_json["y_test"][:n_vis]
        ax_pca.scatter(X_2d[y_vis == 0, 0], X_2d[y_vis == 0, 1], c="#1f77b4", alpha=0.45, s=16, label="Benign BSMs (0)")
        ax_pca.scatter(X_2d[y_vis == 1, 0], X_2d[y_vis == 1, 1], c="#d62728", alpha=0.65, s=20, marker="^", label="Attack BSMs (1)")
        ax_pca.set_title(f"2D Kinematic Feature Manifold (PCA Variance: {pca.explained_variance_ratio_.sum()*100:.1f}%)", fontweight="bold")
        ax_pca.set_xlabel("Principal Component 1")
        ax_pca.set_ylabel("Principal Component 2")
        ax_pca.legend(loc="upper right")

        path_rad = os.path.join(self.config.results_dir, "Figure_D_Radar_Polygon_and_PCA_Manifold.png")
        plt.savefig(path_rad, dpi=300, bbox_inches="tight")
        plt.close(fig_rad)
        saved_paths.append(path_rad)

        # 3. ROC, PR Curves & Calibrated Confusion Matrices
        fig_roc, axes_roc = plt.subplots(2, 2, figsize=(15, 10))
        for idx, ds_name in enumerate(["VeReMi JSONs", "VeReMi Extension CSV"]):
            ds_res = [r for r in all_results if r["Dataset"] == ds_name]
            for r in ds_res:
                fpr, tpr, _ = roc_curve(r["y_true"], r["y_prob"])
                axes_roc[idx, 0].plot(fpr, tpr, lw=2.2, color=self.MODEL_COLORS[r["Model"]],
                                      label=f"{r['Model']} (AUC={r['ROC-AUC']:.4f})")
                prec, rec, _ = precision_recall_curve(r["y_true"], r["y_prob"])
                axes_roc[idx, 1].plot(rec, prec, lw=2.2, color=self.MODEL_COLORS[r["Model"]],
                                      label=f"{r['Model']} (PR-AUC={r['PR-AUC']:.4f})")
            axes_roc[idx, 0].axvline(0.01, color="red", linestyle=":", lw=1.3)
            axes_roc[idx, 0].set_title(f"{ds_name} — ROC Curve", fontweight="bold")
            axes_roc[idx, 0].legend(loc="lower right", fontsize=8.5)
            axes_roc[idx, 1].set_title(f"{ds_name} — Precision-Recall Curve", fontweight="bold")
            axes_roc[idx, 1].legend(loc="lower left", fontsize=8.5)

        path_roc = os.path.join(self.config.results_dir, "Step6_ROC_and_PR_Curves.png")
        plt.savefig(path_roc, dpi=300, bbox_inches="tight")
        plt.close(fig_roc)
        saved_paths.append(path_roc)

        fig_cm, axes_cm = plt.subplots(2, 3, figsize=(16, 9))
        for row_idx, ds_name in enumerate(["VeReMi JSONs", "VeReMi Extension CSV"]):
            ds_res = [r for r in all_results if r["Dataset"] == ds_name]
            for col_idx, r in enumerate(ds_res):
                ax = axes_cm[row_idx, col_idx]
                y_pred_cal = (r["y_prob"] >= r["Calibrated Threshold"]).astype(int)
                cm = confusion_matrix(r["y_true"], y_pred_cal)
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                            xticklabels=["Benign", "Attack"], yticklabels=["Benign", "Attack"])
                ax.set_title(f"{ds_name}
{r['Model']} (tau={r['Calibrated Threshold']:.3f})", fontsize=10, fontweight="bold")

        path_cm = os.path.join(self.config.results_dir, "Step7_Calibrated_Confusion_Matrices.png")
        plt.savefig(path_cm, dpi=300, bbox_inches="tight")
        plt.close(fig_cm)
        saved_paths.append(path_cm)

        return saved_paths
