# Intrusion and Misbehavior Detection in Vehicular Ad-Hoc Networks (VANETs) Using Machine Learning

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-green.svg)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A modular, class-based, end-to-end machine learning and deep learning research framework for detecting cyberattacks and kinematic telemetry falsifications in **Connected and Autonomous Vehicles (CAVs)** operating over **Vehicle-to-Everything (V2X)** wireless networks.

---

## Table of Contents
1. [Problem Statement & Motivation](#1-problem-statement--motivation)
2. [System Architecture & Research Pipeline](#2-system-architecture--research-pipeline)
3. [Datasets & Download Links](#3-datasets--download-links)
4. [Mathematical Formulation of Models](#4-mathematical-formulation-of-models)
5. [Project Folder Structure](#5-project-folder-structure)
6. [Installation & Execution Guide](#6-installation--execution-guide)
7. [Experimental Results & Visual Analytics](#7-experimental-results--visual-analytics)
8. [References](#8-references)

---

## 1. Problem Statement & Motivation
Connected vehicles broadcast **Basic Safety Messages (BSMs)** containing real-time position, velocity, acceleration, and heading vectors over open wireless channels. While cryptographic Public Key Infrastructure (PKI) validates sender identity, it **cannot detect authenticated insider attackers** transmitting physically falsified kinematics (e.g., constant position offsets, random speed falsifications, Sybil grids, or DoS flooding).

Key technical challenges addressed by this framework:
- **High-Speed Topology Dynamics:** Rapid vehicular movement invalidates static rule-based intrusion thresholds.
- **Stealth Insider Falsifications:** Low-magnitude coordinate offsets evade single-packet tabular inspection.
- **Severe Class Imbalance:** Rare attack bursts vs. benign traffic degrade recall unless handled without test-set leakage.
- **Ultra-Low False Alarm Constraints:** Safety-critical On-Board Units (OBUs) require **False Positive Rates (FPR) < 1%** with low-millisecond streaming latency.

---

## 2. System Architecture & Research Pipeline

![End-to-End Research Methodology Blueprint](assets/figures/Diagram_A_Research_Methodology_Blueprint.png)

Our pipeline executes modular stages from raw telemetry ingestion to real-time OBU streaming simulation:
1. **Multi-Source V2X Data Ingestion (`data/loader.py`):** Parses raw newline-delimited VeReMi JSON traces (`type == 3` neighbor BSMs) and chunked VeReMi Extension CSV streams.
2. **Physics-Informed Kinematic & Temporal Feature Engineering (`data/feature_engineer.py`):** Computes inter-arrival time $\Delta t$, message frequency $1/\Delta t$, kinematic acceleration discrepancy $\Delta a_{\text{err}}$, wrapped heading-angle delta $\Delta\theta$, velocity-heading misalignment, and Euclidean position projection error $\Delta p_{\text{err}}$.
3. **Leakage-Free Balancing & Hybrid Feature Selection (`preprocessing/selector.py`):** Applies `StandardScaler` and `SMOTE-Tomek` strictly on training splits and ranks features via combined normalized **ANOVA F-test** and **Mutual Information (MI)**.
4. **Built-in Baselines vs. Custom Scratch Architecture (`models/`):** Benchmarks **XGBoost** and **LightGBM** against our custom PyTorch **PK-TCAN** architecture.
5. **Safety-Critical Threshold Calibration (`evaluation/evaluator.py`):** Tunes decision thresholds $\tau$ to guarantee $\text{FPR} \le 1.0\%$.
6. **IEEE Publication-Grade Visual Analytics (`evaluation/visualizer.py`):** Exports 300 DPI architectural block diagrams, attack taxonomy word clouds, correlation matrices, radar polygons, 2D PCA manifolds, ROC/PR curves, and calibrated confusion matrices.
7. **Real-Time V2X Streaming Simulator (`simulation/stream_simulator.py`):** Replays BSM streams packet-by-packet through a sliding FIFO buffer ($L=8$) to benchmark OBU inference latency.

---

## 3. Datasets & Download Links

This project evaluates cross-dataset generalization across two benchmark vehicular security repositories:

| Dataset | Format | Scenarios / Attack Taxonomies | Official Links & Repositories |
| :--- | :--- | :--- | :--- |
| **Dataset 1: VeReMi Raw Dataset** *(Vehicular Reference Misbehavior)* | Newline-delimited JSON (`traceJSON-*.json`) | `ConstPos_0709`, `ConstSpeed_1416`, `MixAll_0024` (3D `pos`, `spd`, `acl`, `hed` + noise covariances) | - **Official GitHub:** [https://github.com/VeReMi-dataset/VeReMi](https://github.com/VeReMi-dataset/VeReMi)<br>- **Kaggle Mirror:** [https://www.kaggle.com/datasets/saurabhshahane/veremi-dataset](https://www.kaggle.com/datasets/saurabhshahane/veremi-dataset) |
| **Dataset 2: VeReMi Extension Dataset** | Tabular CSV (`Veremi_final_dataset.csv`) | 19 attack classes (`GridSybil`, `DoS`, `DoSDisruptive`, `DoSRandom`, `DataReplay`, `ConstPosOffset`, `RandomSpeedOffset`, `EventualStop`, `DelayedMessages`, etc.) | - **Official Dataset Portal:** [https://veremi-dataset.github.io/](https://veremi-dataset.github.io/)<br>- **Extension Repository:** [https://github.com/VeReMi-dataset](https://github.com/VeReMi-dataset) |

---

## 4. Mathematical Formulation of Models

![Proposed PK-TCAN Neural Architecture](assets/figures/Diagram_B_PK_TCAN_Neural_Architecture.png)

### 4.1 Baseline Model 1 (Built-in): Extreme Gradient Boosting (XGBoost)
XGBoost constructs an additive tree ensemble $\hat{y}_i^{(K)} = \sum_{k=1}^{K} f_k(\mathbf{x}_i)$ minimizing the second-order Taylor-approximated regularized objective:

$$\mathcal{L}^{(t)} \approx \sum_{i=1}^{N} \left[ g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i) \right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2$$

### 4.2 Baseline Model 2 (Built-in): Light Gradient Boosting Machine (LightGBM)
LightGBM utilizes Gradient-based One-Side Sampling (GOSS) and leaf-wise splitting via estimated variance gain:

$$\tilde{V}_j(d) = \frac{1}{n} \left( \frac{\left(\sum_{x_i \in A_l} g_i + \frac{1-a}{b}\sum_{x_i \in B_l} g_i\right)^2}{n_l^j(d)} + \frac{\left(\sum_{x_i \in A_r} g_i + \frac{1-a}{b}\sum_{x_i \in B_r} g_i\right)^2}{n_r^j(d)} \right)$$

### 4.3 Proposed Novel Architecture (Built from Scratch): PK-TCAN
**PK-TCAN (Physics-Informed Kinematic-Temporal Cross-Attention Network)** processes sliding trajectories $\mathbf{X}_{t-L+1:t} \in \mathbb{R}^{L \times d}$ through:
1. **Multi-Scale Dilated Causal Convolutions** ($r \in \{1, 2, 4\}$) for leak-free temporal feature extraction.
2. **Kinematic-Physics Cross-Attention** weighing reported telemetry $\mathbf{X}_{\text{rep}}$ against physical consistency residuals $\mathbf{X}_{\text{phy}}$:
   $$\mathbf{Z}_{\text{attn}} = \text{Softmax}\left(\frac{(\mathbf{H}\mathbf{W}_Q)(\mathbf{X}_{\text{phy}}\mathbf{W}_K)^\top}{\sqrt{d_k}}\right)(\mathbf{X}_{\text{rep}}\mathbf{W}_V) + \mathbf{H}$$
3. **Custom Physics-Regularized Focal Loss** penalizing physically inconsistent benign predictions:
   $$\mathcal{L}_{\text{PK-TCAN}} = -\alpha_t (1 - p_t)^\gamma \log(p_t) + \lambda_{\text{phy}} \cdot \mathbb{E}\left[ (1 - \hat{y}_i) \cdot \Delta p_{\text{err}, i}^2 \right]$$

---

## 5. Project Folder Structure

```text
vanet_misbehavior_detection_v3/
├── .gitignore                          # Excludes raw datasets, caches, checkpoints & OS artifacts
├── GUIDELINES.md                       # Engineering, reproducibility & extension guidelines
├── README.md                           # Full project documentation, math & embedded figures
├── requirements.txt                    # Python package dependencies
├── main.py                             # End-to-end OOP pipeline orchestrator
├── config/
│   ├── __init__.py
│   └── settings.py                     # ProjectConfig dataclass (paths, seeds, hyperparameters)
├── data/
│   ├── __init__.py
│   ├── loader.py                       # VeReMiDataLoader (JSON traces & Extension CSV)
│   └── feature_engineer.py             # KinematicFeatureEngineer (dt, freq, da_err, dTheta, dp_err)
├── preprocessing/
│   ├── __init__.py
│   └── selector.py                     # LeakageFreePreprocessor (Scaler, SMOTE-Tomek, ANOVA+MI)
├── models/
│   ├── __init__.py
│   ├── base.py                         # BaseMisbehaviorDetector abstract interface
│   ├── baselines.py                    # XGBoostDetector & LightGBMDetector wrappers
│   └── pktcan.py                       # Scratch PyTorch PK_TCAN, CrossAttention & PhysicsLoss
├── evaluation/
│   ├── __init__.py
│   ├── evaluator.py                    # ModelBenchmarkEvaluator (<1% FPR calibration & caching)
│   └── visualizer.py                   # BenchmarkVisualizer (All 300 DPI plots, word clouds & diagrams)
├── simulation/
│   ├── __init__.py
│   └── stream_simulator.py             # RealTimeV2XSimulator (packet-by-packet OBU streaming)
├── assets/
│   └── figures/                        # High-resolution architectural & diagnostic figures
│       ├── Diagram_A_Research_Methodology_Blueprint.png
│       ├── Diagram_B_PK_TCAN_Neural_Architecture.png
│       └── Figure_C_WordCloud_and_Radar_Polygon.png
├── checkpoints/                        # Saved model checkpoints (.joblib / .pt)
└── results/                            # Exported CSV benchmark tables & 300 DPI figures
```

---

## 6. Installation & Execution Guide

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Configure Dataset Paths
Update `base_dir` inside `config/settings.py` (default points to Google Drive `/content/drive/MyDrive/...`, or set to your local directory containing `VeReMi-Dataset/` and `veremi_extension_dataset/`).

### Step 3: Run the End-to-End Modular Pipeline
```bash
python main.py
```
- **First Run:** Loads datasets, computes physics features, balances training splits via SMOTE-Tomek, trains all 3 models, saves checkpoints to `Saved_Models_and_Checkpoints/`, exports all 300 DPI plots & architectural diagrams to `Research_Results_and_Figures/`, and runs the real-time V2X streaming simulator.
- **Subsequent Runs:** With `force_retrain=False` in `config/settings.py`, cached splits and trained model checkpoints load automatically in seconds.

---

## 7. Experimental Results & Visual Analytics

![Attack Word Cloud and Radar Polygon](assets/figures/Figure_C_WordCloud_and_Radar_Polygon.png)

### Cross-Dataset Performance Summary

| Dataset | Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Calibrated Threshold ($	au$) | Calibrated FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **VeReMi JSONs** | **XGBoost (Baseline 1)** | 0.8193 | 0.6955 | 0.8114 | 0.7490 | 0.9056 | 0.8392 | 0.8066 | 0.0100 |
| **VeReMi JSONs** | **LightGBM (Baseline 2)** | 0.8134 | 0.6857 | 0.8096 | 0.7425 | 0.9034 | 0.8356 | 0.7905 | 0.0100 |
| **VeReMi JSONs** | **PK-TCAN (Proposed Scratch)** | 0.6445 | 0.4682 | 0.5150 | 0.4905 | 0.6707 | 0.4781 | 0.8665 | 0.0100 |
| **Extension CSV** | **XGBoost (Baseline 1)** | 0.5131 | 0.4662 | 0.4998 | 0.4824 | 0.5125 | 0.4636 | 0.6561 | 0.0100 |
| **Extension CSV** | **LightGBM (Baseline 2)** | 0.5106 | 0.4642 | 0.5045 | 0.4835 | 0.5136 | 0.4683 | 0.6327 | 0.0099 |
| **Extension CSV** | **PK-TCAN (Proposed Scratch)** | 0.4957 | 0.4537 | 0.5416 | 0.4937 | 0.5023 | 0.4563 | 0.5871 | 0.0100 |

### Real-Time V2X Streaming Simulation Highlights
- **Calibrated Safety Threshold:** $\tau = 0.8665$
- **Mean Streaming Inference Latency:** `4.067 ms/packet`
- **99th Percentile (P99) Latency:** `10.857 ms/packet`

---

## 8. References
1. **Heijden, R. W. van der, Lukaseder, T., & Kargl, F. (2018).** *VeReMi: A Dataset for Comparable Evaluation of Misbehavior Detection in VANETs.* In **Security and Privacy in Communication Networks (SecureComm 2018)**, Lecture Notes of the Institute for Computer Sciences, Social Informatics and Telecommunications Engineering, vol. 254, pp. 318–337. Springer. DOI: `10.1007/978-3-030-01701-9_18`.
2. **Kamel, J., Wolf, M., van der Heijden, R. W., Kaiser, A., Urien, P., & Kargl, F. (2020).** *VeReMi Extension: A Dataset for Comparable Evaluation of Misbehavior Detection in VANETs.* In **ICC 2020 - 2020 IEEE International Conference on Communications (ICC)**, pp. 1–6. IEEE. DOI: `10.1109/ICC40277.2020.9149132`.
3. **Chen, T., & Guestrin, C. (2016).** *XGBoost: A Scalable Tree Boosting System.* In **Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining**, pp. 785–794. ACM. DOI: `10.1145/2939672.2939785`.
4. **Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T. Y. (2017).** *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* In **Advances in Neural Information Processing Systems (NeurIPS 2017)**, vol. 30, pp. 3146–3154.
5. **Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002).** *SMOTE: Synthetic Minority Over-sampling Technique.* **Journal of Artificial Intelligence Research (JAIR)**, 16, 321–357.
6. **Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017).** *Focal Loss for Dense Object Detection.* In **Proceedings of the IEEE International Conference on Computer Vision (ICCV)**, pp. 2980–2988. IEEE.
7. **Bai, S., Kolter, J. Z., & Koltun, V. (2018).** *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling.* arXiv preprint `arXiv:1803.01271`.
8. **Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017).** *Attention Is All You Need.* In **Advances in Neural Information Processing Systems (NeurIPS 2017)**, vol. 30, pp. 5998–6008.
