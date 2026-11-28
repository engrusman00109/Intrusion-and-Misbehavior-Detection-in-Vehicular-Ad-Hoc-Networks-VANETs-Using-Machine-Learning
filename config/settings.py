"""
Centralized configuration module for the VANET Misbehavior Detection pipeline.
Manages directory paths, random seeds, hardware device selection, and model hyperparameters.
"""

import os
import random
from dataclasses import dataclass, field
from typing import List
import numpy as np
import torch


@dataclass
class ProjectConfig:
    """Encapsulates all runtime paths, reproducibility seeds, and hyperparameters."""

    drive_root: str = "/content/drive"
    base_dir: str = (
        "/content/drive/MyDrive/"
        "Project_2_Intrusion and Misbehavior Detection in Vehicular Ad-Hoc Networks (VANETs) Using Machine Learning"
    )
    seed: int = 42
    force_retrain: bool = False

    # Data ingestion parameters
    max_files_per_scenario: int = 45
    csv_row_limit: int = 120_000
    test_size: float = 0.20

    # Feature selection parameters
    top_k_json: int = 20
    top_k_csv: int = 18
    mi_subsample_limit: int = 20_000

    # Sequence & PK-TCAN hyperparameters
    window_len: int = 8
    d_model: int = 64
    dropout: float = 0.20
    num_heads: int = 4
    epochs_json: int = 15
    epochs_csv: int = 12
    batch_size: int = 256
    learning_rate: float = 1.5e-3
    weight_decay: float = 1e-4

    # Physics-Regularized Focal Loss hyperparameters
    focal_alpha: float = 0.50
    focal_gamma: float = 2.00
    lambda_phy: float = 0.05

    # Safety-critical threshold calibration target (False Positive Rate <= 1%)
    max_target_fpr: float = 0.01
    sim_max_packets: int = 500

    # Keywords identifying kinematic/physics consistency features
    physics_keywords: List[str] = field(
        default_factory=lambda: [
            "discrepancy",
            "delta",
            "freq",
            "misalignment",
            "dt",
            "delay",
            "noise",
        ]
    )

    def __post_init__(self) -> None:
        """Initializes derived paths, compute device, and deterministic seeds."""
        self.veremi_dir = os.path.join(self.base_dir, "VeReMi-Dataset")
        self.ext_dir = os.path.join(self.base_dir, "veremi_extension_dataset")
        self.results_dir = os.path.join(self.base_dir, "Research_Results_and_Figures")
        self.checkpoint_dir = os.path.join(self.base_dir, "Saved_Models_and_Checkpoints")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def initialize_environment(self) -> None:
        """Mounts Google Drive if running in Colab, creates output folders, and fixes seeds."""
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        if not os.path.ismount(self.drive_root):
            try:
                from google.colab import drive
                drive.mount(self.drive_root)
            except ImportError:
                pass

        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
