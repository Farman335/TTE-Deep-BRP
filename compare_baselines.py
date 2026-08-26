"""
Trains and evaluates the BiLSTM, Temporal CNN and CapsNet baselines
alongside GAC-CNN on the same fused-feature splits, reproducing the
structure of Tables 2-3 (before/after feature selection).

Usage
-----
    python compare_baselines.py --features results/raw_features.npz --stage after
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from config import Config
from feature_selection import BinaryTreeGrowth
from features import fuse
from models import BiLSTMClassifier, CapsNetClassifier, GACCNN, TemporalCNNClassifier
from utils import compute_metrics, format_metrics, set_seed


def train_simple_classifier(model, X_train, y_train, X_val, y_val, device, epochs=100, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)

    best_mcc, best_state = -1.0, None
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(X_train_t)
        loss = F.cross_entropy(logits, y_train_t)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            prob = F.softmax(val_logits, dim=-1)[:, 1].cpu().numpy()
            pred = (prob >= 0.5).astype(int)
            metrics = compute_metrics(y_val, pred, prob)
        if metrics["MCC"] > best_mcc:
            best_mcc = metrics["MCC"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def evaluate(model, X_test, y_test, device):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32, device=device))
        prob = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    return compute_metrics(y_test, (prob >= 0.5).astype(int), prob)


def main():
    parser = argparse.ArgumentParser(description="Compare baselines against GAC-CNN")
    parser.add_argument("--features", type=str, default="results/raw_features.npz")
    parser.add_argument("--stage", type=str, choices=["before", "after"], default="after",
                         help="'before' = full descriptors (Table 2); "
                              "'after' = BTG-selected descriptors (Table 3)")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    cfg = Config()
    set_seed(cfg.seed)
    device = args.device if torch.cuda.is_available() else "cpu"

    data = np.load(args.features)
    ft, esm2, tac, y = data["train_fasttext"], data["train_esm2"], data["train_tac"], data["train_y"]
    ft_test, esm2_test, tac_test, y_test = (
        data["test_fasttext"], data["test_esm2"], data["test_tac"], data["test_y"]
    )

    scaler_ft, scaler_esm2, scaler_tac = StandardScaler(), StandardScaler(), StandardScaler()
    ft = scaler_ft.fit_transform(ft)
    esm2 = scaler_esm2.fit_transform(esm2)
    tac = scaler_tac.fit_transform(tac)
    ft_test = scaler_ft.transform(ft_test)
    esm2_test = scaler_esm2.transform(esm2_test)
    tac_test = scaler_tac.transform(tac_test)

    if args.stage == "after":
        btg_ft = BinaryTreeGrowth(cfg.btg_selected_fasttext, random_state=cfg.seed).fit(ft, y)
        btg_esm2 = BinaryTreeGrowth(cfg.btg_selected_esm2, random_state=cfg.seed).fit(esm2, y)
        btg_tac = BinaryTreeGrowth(cfg.btg_selected_tac, random_state=cfg.seed).fit(tac, y)
        X_train = fuse(ft[:, btg_ft.mask], esm2[:, btg_esm2.mask], tac[:, btg_tac.mask])
        X_test = fuse(ft_test[:, btg_ft.mask], esm2_test[:, btg_esm2.mask], tac_test[:, btg_tac.mask])
    else:
        X_train = fuse(ft, esm2, tac)
        X_test = fuse(ft_test, esm2_test, tac_test)

    n_val = int(0.2 * len(y))
    idx = np.random.RandomState(cfg.seed).permutation(len(y))
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    results = {}

    bilstm = BiLSTMClassifier(feature_dim=X_train.shape[1]).to(device)
    bilstm = train_simple_classifier(bilstm, X_train[train_idx], y[train_idx], X_train[val_idx], y[val_idx], device)
    results["BiLSTM"] = evaluate(bilstm, X_test, y_test, device)

    tcn = TemporalCNNClassifier(feature_dim=X_train.shape[1]).to(device)
    tcn = train_simple_classifier(tcn, X_train[train_idx], y[train_idx], X_train[val_idx], y[val_idx], device)
    results["Temporal CNN"] = evaluate(tcn, X_test, y_test, device)

    caps = CapsNetClassifier(feature_dim=X_train.shape[1], cfg=cfg).to(device)
    caps = train_simple_classifier(caps, X_train[train_idx], y[train_idx], X_train[val_idx], y[val_idx], device)
    results["CapsNet"] = evaluate(caps, X_test, y_test, device)

    gac = GACCNN(feature_dim=X_train.shape[1], cfg=cfg).to(device)
    opt = torch.optim.Adam(gac.parameters(), lr=cfg.generator_lr)
    X_tr_t = torch.tensor(X_train[train_idx], dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y[train_idx], dtype=torch.long, device=device)
    for _ in range(100):
        opt.zero_grad()
        out = gac.classify(X_tr_t)
        loss = F.cross_entropy(out["logits"], y_tr_t)
        loss.backward()
        opt.step()
    gac.eval()
    with torch.no_grad():
        out = gac.classify(torch.tensor(X_test, dtype=torch.float32, device=device))
        prob = F.softmax(out["logits"], dim=-1)[:, 1].cpu().numpy()
    results["GAC-CNN (classifier branches only)"] = compute_metrics(y_test, (prob >= 0.5).astype(int), prob)
    print("\nNOTE: this quick comparison trains GAC-CNN's classifier branches only "
          "(cross-entropy loss, no GAN/margin loss) for a fast, like-for-like baseline "
          "table. For the full training recipe (GAN augmentation + capsule margin loss + "
          "nested cross-validation), use train.py.")

    print(f"\n=== Results ({'before' if args.stage == 'before' else 'after'} feature selection) ===")
    for name, metrics in results.items():
        print(f"  {name}: {format_metrics(metrics)}")


if __name__ == "__main__":
    main()
