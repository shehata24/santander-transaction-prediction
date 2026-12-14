"""Per-feature neural network with shared weights (a neural additive model).

Every one of the 200 features goes through the *same* small network, together with a learned feature-ID embedding.
The network outputs one score per feature and the logit is their sum:

    logit(x) = bias + sum_k f(x_k, e_k)

This matches the EDA's finding that the features are independent given the class: the log-odds of an
independent-feature model is exactly a sum of per-feature terms (the idea behind Naive Bayes), but here each term
f is learned instead of assumed Gaussian. Sharing f across features gives it 200x more training examples.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn


class PerFeatureNet(nn.Module):
    """Shared per-feature network. `periodic > 0` adds periodic embeddings of every input (Gorishniy et al., 2022):
    each value x also enters as sin(2*pi*w*x) and cos(2*pi*w*x) for `periodic` learned frequencies w per feature and
    input, which makes sharp, local shapes (floors, spikes) much easier to represent than with x alone."""

    def __init__(self, n_features: int, n_inputs: int, id_dim: int = 8, hidden: int = 64, dropout: float = 0.1,
                 periodic: int = 0, periodic_sigma: float = 0.5):
        super().__init__()
        self.feature_id = nn.Embedding(n_features, id_dim)
        self.periodic = periodic
        width = n_inputs + id_dim
        if periodic:
            self.freq = nn.Parameter(torch.randn(n_features, n_inputs, periodic) * periodic_sigma)
            width += 2 * n_inputs * periodic
        self.shared = nn.Sequential(
            nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def per_feature_scores(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, n_features, n_inputs) -> (batch, n_features) per-feature contributions to the logit."""
        parts = [x, self.feature_id.weight.unsqueeze(0).expand(x.shape[0], -1, -1)]
        if self.periodic:
            angle = 2 * torch.pi * x.unsqueeze(-1) * self.freq                  # (batch, F, n_inputs, periodic)
            parts += [torch.sin(angle).flatten(2), torch.cos(angle).flatten(2)]
        return self.shared(torch.cat(parts, dim=-1)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.per_feature_scores(x).sum(dim=1) + self.bias


def to_feature_tensor(X: np.ndarray, n_features: int, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
    """[block_0 | block_1 | ...] matrix -> standardized (rows, n_features, n_blocks) tensor; NaN -> 0 after scaling."""
    Z = (np.asarray(X, dtype=np.float32) - mean) / std
    Z = np.nan_to_num(Z, nan=0.0)
    n_blocks = Z.shape[1] // n_features
    return torch.from_numpy(Z.reshape(len(Z), n_blocks, n_features).transpose(0, 2, 1).copy())


def shuffle_within_class(xb: torch.Tensor, yb: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Within each class, give every feature (all its inputs together) an independent random permutation of rows."""
    out = xb.clone()
    n_feat = xb.shape[1]
    for cls in (0.0, 1.0):
        idx = torch.nonzero(yb == cls, as_tuple=True)[0]
        if len(idx) < 2:
            continue
        block = xb[idx]                                                      # (n, F, C)
        perm = torch.argsort(torch.rand(len(idx), n_feat, generator=generator), dim=0).to(xb.device)
        out[idx] = block[perm, torch.arange(n_feat, device=xb.device)]
    return out


def nn_fit_predict(n_features: int, augment: bool = False, epochs: int = 60, patience: int = 5,
                   batch_size: int = 256, lr: float = 2e-3, seed: int = 0, threads: int = 12,
                   device: str = "auto", schedule: str = "plateau", **net_kwargs):
    """fit_predict for src.cv.run_cv. Scaling is fitted on the fold's training rows only; early stopping on
    validation AUC restores the best epoch. `device="auto"` uses a CUDA GPU when one is available.

    schedule="plateau": Adam at `lr`, halved when validation AUC stalls, early stopping with `patience`.
    schedule="onecycle": the 1st-place recipe, a one-cycle learning rate peaking at `lr` over exactly `epochs`
    epochs (no early stop); the best epoch by validation AUC is kept.

    Defaults come from a check on a 40k-row subset of the real data: batch 256 reached 0.889 AUC (Naive Bayes:
    0.883) while batch 1024 reached only 0.829 in the same 40 epochs, and both were still improving at epoch 40.
    """
    torch.set_num_threads(threads)
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                       ("cpu" if device == "auto" else device))

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        mean = np.nanmean(X_tr, axis=0).astype(np.float32)
        std = (np.nanstd(X_tr, axis=0) + 1e-6).astype(np.float32)
        t_tr, t_va, t_te = (to_feature_tensor(a, n_features, mean, std).to(dev) for a in (X_tr, X_va, X_te))
        y_t = torch.from_numpy(np.asarray(y_tr, dtype=np.float32)).to(dev)

        model = PerFeatureNet(n_features, t_tr.shape[2], **net_kwargs).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        steps = (len(t_tr) + batch_size - 1) // batch_size
        if schedule == "onecycle":
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps)
        else:
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
        loss_fn = nn.BCEWithLogitsLoss()

        def predict(t):
            model.eval()
            with torch.no_grad():
                return torch.cat([torch.sigmoid(model(t[i:i + 8192])) for i in range(0, len(t), 8192)]).cpu().numpy()

        best_auc, best_state, best_epoch, waited = -1.0, None, 0, 0
        for epoch in range(epochs):
            model.train()
            order = torch.randperm(len(t_tr), generator=gen).to(dev)
            for i in range(0, len(order), batch_size):
                b = order[i:i + batch_size]
                xb, yb = t_tr[b], y_t[b]
                if augment:
                    xb = shuffle_within_class(xb, yb, gen)
                opt.zero_grad()
                loss_fn(model(xb), yb).backward()
                opt.step()
                if schedule == "onecycle":
                    sched.step()
            auc = roc_auc_score(y_va, predict(t_va))
            if schedule != "onecycle":
                sched.step(auc)
            if auc > best_auc:
                best_auc, best_state, best_epoch, waited = auc, copy.deepcopy(model.state_dict()), epoch + 1, 0
            else:
                waited += 1
                if schedule != "onecycle" and waited >= patience:
                    break
        model.load_state_dict(best_state)
        return predict(t_va), predict(t_te), {"epochs": best_epoch}

    return fit_predict
