"""
Central configuration for TTE-Deep-BRP.

Values marked "AUTHORS TO CONFIRM" reproduce the manuscript's stated
values where the manuscript is explicit (e.g. Table 1 ranges, ESM-2
dimensionality, TAC max lag). Where the manuscript does not give a
precise figure (e.g. the exact FastText embedding dimension, or the
alpha weighting between accuracy and feature-reduction in the BTG
fitness function), a documented default is provided and must be
confirmed/overridden by the authors before results are treated as a
reproduction of the published numbers.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    # --- data (Section 2.1) ---
    data_root: str = "data"
    cdhit_identity_threshold: float = 0.25   # Section 2.1.2
    min_seq_len: int = 50
    max_seq_len: int = 1000
    train_test_split: float = 0.20           # Section 2.1.3, stratified 80:20
    seed: int = 42

    # --- FastText (Section 2.2.1) ---
    # AUTHORS TO CONFIRM: exact embedding dimension / k-mer size used to
    # produce the results in Tables 2-3. 100-d, 3-6 character n-grams is a
    # reasonable gensim FastText default and is used here as a placeholder.
    fasttext_vector_size: int = 100
    fasttext_window: int = 5
    fasttext_min_n: int = 3
    fasttext_max_n: int = 6
    fasttext_epochs: int = 10

    # --- ESM-2 (Section 2.2.2) ---
    # facebook/esm2_t33_650M_UR50D is the checkpoint whose hidden size is
    # 1280, matching the manuscript's reported representation.
    esm2_checkpoint: str = "facebook/esm2_t33_650M_UR50D"
    esm2_dim: int = 1280

    # --- TAC (Section 2.2.3) ---
    tac_max_lag: int = 26
    # AUTHORS TO CONFIRM: the manuscript reports an 80-dimensional TAC
    # descriptor at max lag 26. With 4 channels (sin(phi), cos(phi),
    # sin(psi), cos(psi)) and lags 1..max_lag this implementation produces
    # 4 * max_lag features (104 at max_lag=26). Set tac_channels /
    # tac_max_lag to whatever combination reproduces the reported 80-d
    # descriptor once the exact channel composition is confirmed.
    tac_channels: int = 4
    tac_use_structure: bool = True  # if False, raises rather than silently faking angles

    # --- BTG feature selection (Section 2.3) ---
    btg_population_size: int = 30
    btg_max_generations: int = 100
    btg_mutation_rate: float = 0.05
    # AUTHORS TO CONFIRM: exact weighting between accuracy and feature
    # reduction in the fitness function.
    btg_fitness_alpha: float = 0.9  # fitness = alpha*accuracy + (1-alpha)*reduction_ratio
    btg_patience: int = 15          # generations without improvement before stopping
    btg_surrogate_cv_folds: int = 3
    btg_selected_fasttext: int = 21   # Section 2.3, reported optimal counts
    btg_selected_esm2: int = 112
    btg_selected_tac: int = 33

    # --- GAC-CNN hyperparameters (Table 1 + Section 2.6) ---
    primary_capsule_dim: int = 16     # d_p, range [8, 16, 32]
    digit_capsule_dim: int = 32       # d_k, range [16, 32, 64]
    routing_iterations: int = 3       # r, range [2, 3, 5]
    cnn_kernel_size: int = 5          # k, range [3, 5, 7]
    lambda_capsG: float = 1.0         # CapsGAN loss weight, range [0.5, 1.0, 2.0]
    lambda_capsD: float = 2.0
    capsule_dropout: float = 0.2      # p_caps -- AUTHORS TO CONFIRM search range
    gradient_penalty_lambda: float = 5.0  # lambda_GP -- AUTHORS TO CONFIRM search range
    n_digit_capsules: int = 2         # binary classification (BRP / non-BRP)

    # --- training configuration (Section 2.6-2.7.1) ---
    batch_size: int = 32
    epochs: int = 200
    generator_lr: float = 5e-4
    discriminator_lr: float = 1e-4
    early_stopping_patience: int = 15
    outer_cv_folds: int = 5
    inner_val_fraction: float = 0.2

    # --- misc ---
    device: str = "cuda"
    checkpoint_dir: str = "checkpoints"
    results_dir: str = "results"
