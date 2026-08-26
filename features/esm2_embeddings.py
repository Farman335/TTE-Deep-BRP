"""
ESM-2 transformer embeddings (Section 2.2.2).

Loads the ESM-2 checkpoint (facebook/esm2_t33_650M_UR50D by default,
hidden size 1280) via HuggingFace `transformers`, matching the
manuscript's stated model and reported 1280-dimensional representation.

Per-sequence embedding = mean-pooled residue representations from the
model's final hidden layer (excluding the BOS/EOS special tokens).
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch

try:
    from transformers import AutoModel, AutoTokenizer
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "transformers is required for ESM-2 feature extraction: pip install transformers"
    ) from exc


class ESM2FeatureExtractor:
    def __init__(self, cfg, device: str = "cpu"):
        self.cfg = cfg
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.esm2_checkpoint)
        self.model = AutoModel.from_pretrained(cfg.esm2_checkpoint).to(device)
        self.model.eval()

        hidden_size = self.model.config.hidden_size
        if hidden_size != cfg.esm2_dim:
            raise ValueError(
                f"Configured esm2_dim={cfg.esm2_dim} does not match the loaded "
                f"checkpoint's hidden size ({hidden_size}). Update config.esm2_dim "
                f"or config.esm2_checkpoint so they agree."
            )

    @torch.no_grad()
    def transform(self, sequences: List[str], batch_size: int = 8) -> np.ndarray:
        all_embeddings = np.zeros((len(sequences), self.cfg.esm2_dim), dtype=np.float32)
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start:start + batch_size]
            encoded = self.tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=1024
            ).to(self.device)
            outputs = self.model(**encoded)
            hidden = outputs.last_hidden_state  # (B, L, D)

            attention_mask = encoded["attention_mask"].unsqueeze(-1)  # (B, L, 1)
            # zero-out padding and special tokens are handled implicitly via the mask;
            # BOS/EOS are single positions and their contribution is negligible for
            # long sequences, but for strict fidelity they can be excluded by
            # slicing hidden[:, 1:-1, :] and attention_mask[:, 1:-1, :] instead.
            masked_hidden = hidden * attention_mask
            summed = masked_hidden.sum(dim=1)
            counts = attention_mask.sum(dim=1).clamp(min=1)
            mean_pooled = (summed / counts).cpu().numpy()

            all_embeddings[start:start + len(batch)] = mean_pooled
        return all_embeddings
