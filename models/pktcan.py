"""
Proposed Novel Architecture (Built from Scratch in PyTorch):
Physics-Informed Kinematic-Temporal Cross-Attention Network (PK-TCAN).
"""

from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from config.settings import ProjectConfig
from models.base import BaseMisbehaviorDetector


class SlidingWindowBuilder:
    """Utility class converting tabular feature matrices into causal trajectory sequences."""

    @staticmethod
    def build(
        X: np.ndarray, y: Optional[np.ndarray] = None, window_len: int = 8
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        _, f_dim = X.shape
        pad = np.repeat(X[0:1], window_len - 1, axis=0)
        X_padded = np.vstack([pad, X])
        windows = np.lib.stride_tricks.sliding_window_view(
            X_padded, window_shape=(window_len, f_dim)
        )[:, 0, :, :]
        y_out = y.astype(np.float32) if y is not None else None
        return windows.astype(np.float32), y_out


class DilatedCausalBlock(nn.Module):
    """1D Dilated Causal Convolution block with residual skip connection and GELU activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=self.padding,
            dilation=dilation,
        )
        self.norm = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.residual = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.padding > 0:
            out = out[:, :, : -self.padding]
        out = F.gelu(self.norm(out))
        out = self.dropout(out)
        return out + self.residual(x)


class KinematicCrossAttention(nn.Module):
    """Multi-head cross-attention module querying physical residuals against reported telemetry."""

    def __init__(self, d_model: int, d_phy: int, d_rep: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_phy, d_model)
        self.W_v = nn.Linear(d_rep, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self, h_temp: torch.Tensor, x_phy: torch.Tensor, x_rep: torch.Tensor
    ) -> torch.Tensor:
        B, L, D = h_temp.shape
        Q = self.W_q(h_temp).view(B, L, self.num_heads, self.d_head).transpose(1, 2)
        K = self.W_k(x_phy).view(B, L, self.num_heads, self.d_head).transpose(1, 2)
        V = self.W_v(x_rep).view(B, L, self.num_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_head)
        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, V).transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(context) + h_temp


class PK_TCAN(nn.Module):
    """Core PyTorch neural architecture for Physics-Informed Kinematic-Temporal Cross-Attention."""

    def __init__(
        self,
        num_features: int,
        phy_indices: List[int],
        d_model: int = 64,
        dropout: float = 0.2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.phy_indices = phy_indices if phy_indices else list(range(num_features))
        rep_indices = [i for i in range(num_features) if i not in self.phy_indices]
        self.rep_indices = rep_indices if rep_indices else list(range(num_features))

        self.input_proj = nn.Linear(num_features, d_model)
        self.tcn1 = DilatedCausalBlock(d_model, d_model, kernel_size=3, dilation=1, dropout=dropout)
        self.tcn2 = DilatedCausalBlock(d_model, d_model, kernel_size=3, dilation=2, dropout=dropout)
        self.tcn3 = DilatedCausalBlock(d_model, d_model, kernel_size=3, dilation=4, dropout=dropout)

        self.cross_attn = KinematicCrossAttention(
            d_model=d_model,
            d_phy=len(self.phy_indices),
            d_rep=len(self.rep_indices),
            num_heads=num_heads,
        )
        self.layer_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        x_phy = x_seq[:, :, self.phy_indices]
        x_rep = x_seq[:, :, self.rep_indices]

        h = F.gelu(self.input_proj(x_seq)).transpose(1, 2)
        h = self.tcn1(h)
        h = self.tcn2(h)
        h = self.tcn3(h).transpose(1, 2)

        z = self.layer_norm(self.cross_attn(h, x_phy, x_rep))
        feat = torch.cat([z[:, -1, :], z.mean(dim=1)], dim=-1)
        return self.classifier(feat).squeeze(-1)


class PhysicsRegularizedFocalLoss(nn.Module):
    """Custom objective combining Focal Loss with a kinematic consistency residual penalty."""

    def __init__(self, alpha: float = 0.5, gamma: float = 2.0, lambda_phy: float = 0.05) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.lambda_phy = lambda_phy

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor, phy_residual_sq: torch.Tensor
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        focal_term = self.alpha * ((1.0 - pt) ** self.gamma) * bce
        physics_penalty = self.lambda_phy * (1.0 - probs) * torch.clamp(phy_residual_sq, 0.0, 10.0)
        return (focal_term + physics_penalty).mean()


class PKTCANDetector(BaseMisbehaviorDetector):
    """High-level detector wrapper managing PK-TCAN training, checkpointing, and inference."""

    def __init__(self, config: ProjectConfig, epochs: int = 15) -> None:
        super().__init__(name="PK-TCAN (Proposed Scratch)")
        self.config = config
        self.epochs = epochs
        self.model: Optional[PK_TCAN] = None
        self.num_features: int = 0
        self.phy_indices: List[int] = []
        self.selected_features: List[str] = []
        self.best_loss: float = float("inf")
        self.loss_history: List[float] = []

    def _build_network(self, num_features: int, phy_indices: List[int]) -> PK_TCAN:
        return PK_TCAN(
            num_features=num_features,
            phy_indices=phy_indices,
            d_model=self.config.d_model,
            dropout=self.config.dropout,
            num_heads=self.config.num_heads,
        ).to(self.config.device)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, feature_names: List[str]) -> None:
        self.selected_features = feature_names
        self.num_features = len(feature_names)
        self.phy_indices = [
            i
            for i, f in enumerate(feature_names)
            if any(k in f for k in self.config.physics_keywords)
        ]
        disc_idx = (
            feature_names.index("euclid_pos_discrepancy")
            if "euclid_pos_discrepancy" in feature_names
            else 0
        )

        X_tr_seq, y_tr_seq = SlidingWindowBuilder.build(
            X_train, y_train, window_len=self.config.window_len
        )
        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_tr_seq), torch.tensor(y_tr_seq)),
            batch_size=self.config.batch_size,
            shuffle=True,
        )

        self.model = self._build_network(self.num_features, self.phy_indices)
        criterion = PhysicsRegularizedFocalLoss(
            alpha=self.config.focal_alpha,
            gamma=self.config.focal_gamma,
            lambda_phy=self.config.lambda_phy,
        )
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        best_state = None
        self.best_loss = float("inf")
        self.loss_history = []

        self.model.train()
        for ep in range(1, self.epochs + 1):
            epoch_loss = 0.0
            for bx, by in train_loader:
                bx, by = bx.to(self.config.device), by.to(self.config.device)
                optimizer.zero_grad()
                logits = self.model(bx)
                phy_res_sq = bx[:, -1, disc_idx] ** 2
                loss = criterion(logits, by, phy_res_sq)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(bx)
            scheduler.step()

            avg_loss = epoch_loss / len(X_tr_seq)
            self.loss_history.append(avg_loss)
            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

            if ep % 3 == 0 or ep == self.epochs:
                print(f"    Epoch {ep:02d}/{self.epochs:02d} | Loss: {avg_loss:.4f} | Best: {self.best_loss:.4f}")

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.config.device) for k, v in best_state.items()})

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("PKTCANDetector must be trained or loaded before calling predict_proba.")

        X_te_seq, _ = SlidingWindowBuilder.build(
            X_test, None, window_len=self.config.window_len
        )
        test_loader = DataLoader(
            TensorDataset(torch.tensor(X_te_seq)), batch_size=512, shuffle=False
        )

        self.model.eval()
        probs_list: List[np.ndarray] = []
        with torch.no_grad():
            for (bx,) in test_loader:
                bx = bx.to(self.config.device)
                probs = torch.sigmoid(self.model(bx)).cpu().numpy()
                probs_list.append(probs)
        return np.concatenate(probs_list)

    def save(self, filepath: str) -> None:
        if self.model is None:
            raise RuntimeError("Cannot save an uninitialized PKTCANDetector.")
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "best_loss": self.best_loss,
                "loss_history": self.loss_history,
                "num_features": self.num_features,
                "phy_indices": self.phy_indices,
                "selected_features": self.selected_features,
            },
            filepath,
        )

    def load(self, filepath: str) -> None:
        ckpt = torch.load(filepath, map_location=self.config.device)
        self.num_features = ckpt["num_features"]
        self.phy_indices = ckpt["phy_indices"]
        self.selected_features = ckpt.get("selected_features", [])
        self.best_loss = ckpt.get("best_loss", float("inf"))
        self.loss_history = ckpt.get("loss_history", [])
        self.model = self._build_network(self.num_features, self.phy_indices)
        self.model.load_state_dict(ckpt["model_state_dict"])
