"""Threshold selection and imbalance-aware metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

FPR_BUDGET = 0.01  # at most 1% of benign flows may raise an alarm on Validation


def threshold_sweep(y: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    """Precision / recall / FPR / F1 for every distinct cut-off (one pass via ROC)."""
    fpr, tpr, thr = roc_curve(y, score, drop_intermediate=False)
    pos, neg = y.sum(), len(y) - y.sum()
    tp, fp = tpr * pos, fpr * neg
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 1.0)
        f1 = np.where(prec + tpr > 0, 2 * prec * tpr / (prec + tpr), 0.0)
    out = pd.DataFrame({"threshold": thr, "precision": prec, "recall": tpr, "fpr": fpr, "f1": f1})
    return out[np.isfinite(out["threshold"])].reset_index(drop=True)


def pick_threshold(y: np.ndarray, score: np.ndarray, fpr_budget: float = FPR_BUDGET) -> tuple[float, pd.DataFrame]:
    """Operating point = best F1 among cut-offs whose Validation FPR <= budget."""
    sw = threshold_sweep(y, score)
    ok = sw[sw["fpr"] <= fpr_budget]
    best = (ok if len(ok) else sw).sort_values(["f1", "threshold"], ascending=[False, False]).iloc[0]
    return float(best["threshold"]), sw


def evaluate(y: np.ndarray, score: np.ndarray, thr: float) -> dict:
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    has_both = 0 < y.sum() < len(y)
    return {
        "pr_auc": average_precision_score(y, score) if has_both else np.nan,
        "roc_auc": roc_auc_score(y, score) if has_both else np.nan,
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
        "fpr": fp / max(fp + tn, 1),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def per_attack_recall(attack: pd.Series, score: np.ndarray, thr: float) -> pd.Series:
    """Share of each attack type flagged at the locked threshold (BENIGN -> FPR)."""
    flagged = pd.Series(score >= thr, index=attack.index)
    return flagged.groupby(attack).mean()
