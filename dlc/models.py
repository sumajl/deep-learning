"""Classical baselines (Logistic Regression, HistGradientBoosting) and timing helpers."""
from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

LR_GRID = {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}
HGB_GRID = {"learning_rate": [0.05, 0.15], "max_depth": [6, 12], "min_samples_leaf": [20, 200]}


def make_lr(C: float, seed: int = 0) -> LogisticRegression:
    return LogisticRegression(C=C, class_weight="balanced", max_iter=1000, tol=1e-4, random_state=seed)


def make_hgb(learning_rate: float, max_depth: int, min_samples_leaf: int, seed: int = 0) -> HistGradientBoostingClassifier:
    # max_features < 1 makes trees seed-dependent, so multi-seed runs show real variance.
    return HistGradientBoostingClassifier(
        learning_rate=learning_rate, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
        max_iter=300, max_leaf_nodes=63, l2_regularization=1.0, max_features=0.8,
        class_weight="balanced", early_stopping=False, random_state=seed)


def tune(make, grid: dict, Xtr, ytr, Xva, yva) -> pd.DataFrame:
    """Fit every grid point on Train, score PR-AUC on Validation."""
    rows = []
    keys = list(grid)
    for values in itertools.product(*grid.values()):
        params = dict(zip(keys, values))
        t = time.perf_counter()
        m = make(**params).fit(Xtr, ytr)
        fit_s = time.perf_counter() - t
        ap = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        rows.append(params | {"val_pr_auc": ap, "fit_s": fit_s})
    return pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False).reset_index(drop=True)


def timed_fit(model, X, y):
    t = time.perf_counter()
    model.fit(X, y)
    return model, time.perf_counter() - t


def latency_ms_per_1k(predict, X, repeats: int = 3) -> float:
    """Median wall-clock for scoring X, expressed per 1,000 flows."""
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        predict(X)
        times.append(time.perf_counter() - t)
    return float(np.median(times) / len(X) * 1000 * 1000)
