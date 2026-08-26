"""
Baseline classifiers used for comparison in Tables 2-3: BiLSTM, Temporal
CNN, and a standalone CapsNet (i.e. the capsule branch of GAC-CNN
without the GAN augmentation or CNN-branch stacking).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .gac_cnn import CapsuleBranch


class BiLSTMClassifier(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int = 128, n_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1, hidden_size=hidden_dim, num_layers=1,
            batch_first=True, bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, feature_dim) -> treat as a length-`feature_dim` sequence of scalars
        x_seq = x.unsqueeze(-1)  # (B, feature_dim, 1)
        out, (h_n, _) = self.lstm(x_seq)
        h_forward, h_backward = h_n[0], h_n[1]
        h = torch.cat([h_forward, h_backward], dim=-1)
        return self.classifier(self.dropout(h))


class TemporalCNNClassifier(nn.Module):
    """A dilated-convolution Temporal CNN (TCN-style) baseline."""

    def __init__(self, feature_dim: int, channels: int = 64, n_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=3, padding=1, dilation=1),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=4, dilation=4),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_seq = x.unsqueeze(1)  # (B, 1, feature_dim)
        feat = self.net(x_seq).squeeze(-1)
        return self.classifier(self.dropout(feat))


class CapsNetClassifier(nn.Module):
    """Standalone capsule-network baseline (no GAN augmentation, no CNN
    stacking) -- isolates the contribution of the capsule branch alone
    for the ablation study."""

    def __init__(self, feature_dim: int, cfg, n_classes: int = 2):
        super().__init__()
        self.capsule_branch = CapsuleBranch(
            in_channels=1,
            primary_dim=cfg.primary_capsule_dim,
            digit_dim=cfg.digit_capsule_dim,
            n_digit_capsules=n_classes,
            routing_iterations=cfg.routing_iterations,
            kernel_size=cfg.cnn_kernel_size,
            dropout=cfg.capsule_dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_seq = x.unsqueeze(1)
        lengths, _ = self.capsule_branch(x_seq)
        return lengths  # capsule length acts as the class score
