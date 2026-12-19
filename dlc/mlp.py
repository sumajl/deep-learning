"""PyTorch residual MLP, imbalance-aware losses and an early-stopping trainer."""
from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import nn


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ResidualBlock(nn.Module):
    """Pre-norm residual block: x + Dropout(Linear(GELU(BatchNorm(x))))."""

    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.norm = nn.BatchNorm1d(width)
        self.fc = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.fc(F.gelu(self.norm(x))))


class FlowMLP(nn.Module):
    """Stem -> 2 residual blocks -> bottleneck -> logit.

    The identity paths keep gradients healthy across the stack, and the 64-unit
    bottleneck compresses ~60 correlated flow statistics into a compact code
    before the decision layer."""

    def __init__(self, n_in: int, width: int = 256, bottleneck: int = 64, n_blocks: int = 2, dropout: float = 0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(n_in, width), nn.BatchNorm1d(width), nn.GELU())
        self.blocks = nn.Sequential(*[ResidualBlock(width, dropout) for _ in range(n_blocks)])
        self.neck = nn.Sequential(nn.BatchNorm1d(width), nn.Linear(width, bottleneck), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Linear(bottleneck, 1)

    def forward(self, x):
        return self.head(self.neck(self.blocks(self.stem(x)))).squeeze(-1)


class FocalLoss(nn.Module):
    """Binary focal loss; alpha weights the positive class, gamma down-weights easy flows."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p_t = torch.exp(-bce)
        a_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        return (a_t * (1 - p_t) ** self.gamma * bce).mean()


def make_loss(kind: str, pos_weight: float) -> nn.Module:
    if kind == "wbce":
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32))
    if kind == "focal":
        return FocalLoss(alpha=0.75, gamma=2.0)
    raise ValueError(kind)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict_logits(model: nn.Module, X: torch.Tensor, batch: int = 65536) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    return torch.cat([model(X[i:i + batch].to(dev)).cpu() for i in range(0, len(X), batch)]).numpy()


def predict_proba(model: nn.Module, X) -> np.ndarray:
    X = torch.as_tensor(X, dtype=torch.float32)
    return 1.0 / (1.0 + np.exp(-predict_logits(model, X)))


def train_mlp(Xtr, ytr, Xva, yva, *, seed: int = 42, lr: float = 1e-3, weight_decay: float = 1e-4,
              loss: str = "wbce", max_epochs: int = 30, patience: int = 5, batch: int = 2048,
              width: int = 256, dropout: float = 0.2, verbose: bool = False):
    """AdamW + cosine-annealed LR; early stopping on Validation PR-AUC with
    restoration of the best checkpoint. Returns (model, history, train_seconds)."""
    seed_everything(seed)
    # On a GPU (e.g. Colab T4) the whole Train matrix fits in device memory; on CPU nothing moves.
    Xtr_t = torch.as_tensor(Xtr, dtype=torch.float32).to(DEVICE)
    ytr_t = torch.as_tensor(ytr, dtype=torch.float32).to(DEVICE)
    Xva_t = torch.as_tensor(Xva, dtype=torch.float32)
    yva_t = torch.as_tensor(yva, dtype=torch.float32)

    pos_weight = float((len(ytr) - ytr.sum()) / ytr.sum())
    model = FlowMLP(Xtr.shape[1], width=width, dropout=dropout).to(DEVICE)
    crit = make_loss(loss, pos_weight).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.01)
    gen = torch.Generator().manual_seed(seed)

    best_ap, best_state, best_epoch, bad = -1.0, None, 0, 0
    history = []
    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=gen).to(DEVICE)
        tot, n = 0.0, 0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            if len(idx) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            out = crit(model(Xtr_t[idx]), ytr_t[idx])
            out.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += out.item() * len(idx)
            n += len(idx)
        sched.step()
        va_logits = torch.as_tensor(predict_logits(model, Xva_t))
        va_loss = crit.cpu()(va_logits, yva_t).item()
        crit.to(DEVICE)
        va_ap = average_precision_score(yva, torch.sigmoid(va_logits).numpy())
        history.append({"epoch": epoch, "train_loss": tot / n, "val_loss": va_loss,
                        "val_pr_auc": va_ap, "lr": opt.param_groups[0]["lr"]})
        if verbose:
            print(f"ep {epoch:2d} train {tot / n:.4f} val {va_loss:.4f} AP {va_ap:.5f}")
        if va_ap > best_ap + 1e-5:
            best_ap, best_epoch, bad = va_ap, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    train_s = time.perf_counter() - t0
    # Return a CPU model so callers (pickling, sklearn-style scoring) never depend on the device.
    model = model.cpu()
    model.load_state_dict(best_state)
    model.eval()
    for h in history:
        h["best_epoch"] = best_epoch
    return model, history, train_s
