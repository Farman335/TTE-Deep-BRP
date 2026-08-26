"""
Generative Adversarial Capsule Convolutional Neural Network (GAC-CNN),
Section 2.5.

Implements four components:

    1. A GAN (generator + Wasserstein critic/discriminator with gradient
       penalty) that augments the training distribution of fused
       feature vectors.
    2. A 1D-CNN branch for local pattern extraction over the fused
       feature vector.
    3. A genuine Capsule Network branch with squash non-linearity and
       dynamic routing-by-agreement.
    4. A stacking meta-classifier that combines the CNN branch and the
       CapsNet branch's predictions.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def squash(s: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    """Capsule squashing non-linearity: preserves direction, bounds length to [0, 1)."""
    squared_norm = (s ** 2).sum(dim=dim, keepdim=True)
    scale = squared_norm / (1.0 + squared_norm)
    return scale * s / torch.sqrt(squared_norm + eps)


class PrimaryCapsules(nn.Module):
    """Conv1D feature maps -> primary capsule vectors."""

    def __init__(self, in_channels: int, primary_dim: int, n_capsule_maps: int = 8, kernel_size: int = 5):
        super().__init__()
        self.primary_dim = primary_dim
        self.n_capsule_maps = n_capsule_maps
        self.conv = nn.Conv1d(
            in_channels, primary_dim * n_capsule_maps, kernel_size=kernel_size,
            stride=2, padding=kernel_size // 2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        out = self.conv(x)                                  # (B, primary_dim * n_maps, L')
        B, _, L = out.shape
        out = out.view(B, self.n_capsule_maps, self.primary_dim, L)
        out = out.permute(0, 1, 3, 2).reshape(B, -1, self.primary_dim)  # (B, n_capsules, primary_dim)
        return squash(out, dim=-1)


class DigitCapsules(nn.Module):
    """Dynamic routing-by-agreement between primary and digit capsules
    (Sabour et al., 2017), parameterized per Table 1's
    routing_iterations / digit_capsule_dim."""

    def __init__(self, n_primary_capsules: int, primary_dim: int,
                 n_digit_capsules: int, digit_dim: int, routing_iterations: int = 3):
        super().__init__()
        self.n_digit_capsules = n_digit_capsules
        self.routing_iterations = routing_iterations
        self.W = nn.Parameter(
            0.01 * torch.randn(1, n_primary_capsules, n_digit_capsules, digit_dim, primary_dim)
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: (B, n_primary_capsules, primary_dim)
        B, n_primary, _ = u.shape
        u = u.unsqueeze(2).unsqueeze(-1)                      # (B, n_primary, 1, primary_dim, 1)
        W = self.W.expand(B, -1, -1, -1, -1)                  # (B, n_primary, n_digit, digit_dim, primary_dim)
        u_hat = torch.matmul(W, u).squeeze(-1)                # (B, n_primary, n_digit, digit_dim)

        b = torch.zeros(B, n_primary, self.n_digit_capsules, device=u.device)
        v = None
        for it in range(self.routing_iterations):
            c = F.softmax(b, dim=2)                           # coupling coefficients over digit capsules
            s = (c.unsqueeze(-1) * u_hat).sum(dim=1)          # (B, n_digit, digit_dim)
            v = squash(s, dim=-1)
            if it < self.routing_iterations - 1:
                agreement = (u_hat * v.unsqueeze(1)).sum(dim=-1)  # (B, n_primary, n_digit)
                b = b + agreement
        return v  # (B, n_digit_capsules, digit_dim)


class CapsuleBranch(nn.Module):
    def __init__(self, in_channels: int, primary_dim: int, digit_dim: int,
                 n_digit_capsules: int, routing_iterations: int, kernel_size: int,
                 n_primary_maps: int = 8, seq_len_hint: int = 64, dropout: float = 0.2):
        super().__init__()
        self.primary = PrimaryCapsules(in_channels, primary_dim, n_primary_maps, kernel_size)
        # number of primary capsules depends on input length after conv/stride;
        # inferred lazily on first forward pass.
        self._digit: DigitCapsules | None = None
        self.digit_dim = digit_dim
        self.n_digit_capsules = n_digit_capsules
        self.routing_iterations = routing_iterations
        self.dropout = nn.Dropout(dropout)

    def _build_digit_layer(self, n_primary_capsules: int, primary_dim: int, device):
        self._digit = DigitCapsules(
            n_primary_capsules, primary_dim, self.n_digit_capsules, self.digit_dim,
            self.routing_iterations,
        ).to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        primary = self.primary(x)                     # (B, n_primary_capsules, primary_dim)
        primary = self.dropout(primary)
        if self._digit is None:
            self._build_digit_layer(primary.shape[1], primary.shape[2], x.device)
        digit = self._digit(primary)                   # (B, n_digit_capsules, digit_dim)
        # capsule "length" = class probability, per Sabour et al.
        lengths = torch.norm(digit, dim=-1)             # (B, n_digit_capsules)
        return lengths, digit


class CNNBranch(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int = 5, hidden_channels: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(hidden_channels, 2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.net(x).squeeze(-1)   # (B, hidden_channels)
        logits = self.classifier(feat)
        return logits, feat


class Generator(nn.Module):
    """Generates synthetic fused-feature vectors conditioned on class
    label, for GAN-based data augmentation of the (typically imbalanced)
    training distribution."""

    def __init__(self, noise_dim: int, feature_dim: int, n_classes: int = 2, hidden: int = 256):
        super().__init__()
        self.label_embed = nn.Embedding(n_classes, noise_dim)
        self.net = nn.Sequential(
            nn.Linear(noise_dim * 2, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, feature_dim),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cond = self.label_embed(labels)
        x = torch.cat([z, cond], dim=-1)
        return self.net(x)


class Discriminator(nn.Module):
    """Wasserstein critic (no sigmoid; trained with gradient penalty)."""

    def __init__(self, feature_dim: int, n_classes: int = 2, hidden: int = 256):
        super().__init__()
        self.label_embed = nn.Embedding(n_classes, feature_dim)
        self.net = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cond = self.label_embed(labels)
        inp = torch.cat([x, cond], dim=-1)
        return self.net(inp)


def gradient_penalty(discriminator: Discriminator, real: torch.Tensor, fake: torch.Tensor,
                      labels: torch.Tensor, device: str) -> torch.Tensor:
    """WGAN-GP penalty enforcing the 1-Lipschitz constraint (Section 2.6,
    Gradient Penalty Coefficient lambda_GP)."""
    B = real.size(0)
    eps = torch.rand(B, 1, device=device)
    interpolated = (eps * real + (1 - eps) * fake).requires_grad_(True)
    scores = discriminator(interpolated, labels)
    grads = torch.autograd.grad(
        outputs=scores, inputs=interpolated,
        grad_outputs=torch.ones_like(scores),
        create_graph=True, retain_graph=True,
    )[0]
    grad_norm = grads.view(B, -1).norm(2, dim=1)
    return ((grad_norm - 1) ** 2).mean()


class StackingMetaClassifier(nn.Module):
    """Combines CNN-branch and CapsNet-branch predictions (Section 2.5,
    "stacking procedure in which predictions ... from heterogeneous
    learners are combined by a meta-classifier")."""

    def __init__(self, n_classes: int = 2):
        super().__init__()
        # inputs: CNN logits (n_classes) + capsule lengths (n_classes)
        self.meta = nn.Sequential(
            nn.Linear(n_classes * 2, 16),
            nn.ReLU(),
            nn.Linear(16, n_classes),
        )

    def forward(self, cnn_logits: torch.Tensor, capsule_lengths: torch.Tensor) -> torch.Tensor:
        stacked = torch.cat([F.softmax(cnn_logits, dim=-1), capsule_lengths], dim=-1)
        return self.meta(stacked)


class GACCNN(nn.Module):
    """Full GAC-CNN: GAN (generator/discriminator) + CNN branch + Capsule
    branch + stacking meta-classifier, matching Section 2.5's
    description in full."""

    def __init__(self, feature_dim: int, cfg, n_classes: int = 2):
        super().__init__()
        self.cfg = cfg
        self.feature_dim = feature_dim
        self.n_classes = n_classes

        self.generator = Generator(noise_dim=feature_dim, feature_dim=feature_dim, n_classes=n_classes)
        self.discriminator = Discriminator(feature_dim=feature_dim, n_classes=n_classes)

        self.cnn_branch = CNNBranch(in_channels=1, kernel_size=cfg.cnn_kernel_size)
        self.capsule_branch = CapsuleBranch(
            in_channels=1,
            primary_dim=cfg.primary_capsule_dim,
            digit_dim=cfg.digit_capsule_dim,
            n_digit_capsules=cfg.n_digit_capsules,
            routing_iterations=cfg.routing_iterations,
            kernel_size=cfg.cnn_kernel_size,
            dropout=cfg.capsule_dropout,
        )
        self.stacker = StackingMetaClassifier(n_classes=n_classes)

    def classify(self, x: torch.Tensor) -> dict:
        """x: (B, feature_dim) fused feature vectors."""
        x_seq = x.unsqueeze(1)  # (B, 1, feature_dim) -- treat feature vector as a 1-channel sequence
        cnn_logits, _ = self.cnn_branch(x_seq)
        capsule_lengths, capsule_vectors = self.capsule_branch(x_seq)
        final_logits = self.stacker(cnn_logits, capsule_lengths)
        return {
            "logits": final_logits,
            "cnn_logits": cnn_logits,
            "capsule_lengths": capsule_lengths,
            "capsule_vectors": capsule_vectors,
        }

    def forward(self, x: torch.Tensor) -> dict:
        return self.classify(x)

    def generate(self, n_samples: int, labels: torch.Tensor, device: str) -> torch.Tensor:
        z = torch.randn(n_samples, self.feature_dim, device=device)
        return self.generator(z, labels)


def margin_loss(capsule_lengths: torch.Tensor, targets_onehot: torch.Tensor,
                 m_pos: float = 0.9, m_neg: float = 0.1, lam: float = 0.5) -> torch.Tensor:
    """Capsule margin loss (Sabour et al., 2017) -- the "capsule-aware
    loss" referenced in Section 2.6."""
    pos = targets_onehot * F.relu(m_pos - capsule_lengths) ** 2
    neg = (1 - targets_onehot) * lam * F.relu(capsule_lengths - m_neg) ** 2
    return (pos + neg).sum(dim=-1).mean()
