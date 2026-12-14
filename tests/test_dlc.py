"""Fast checks of the leakage-critical helpers on synthetic flows (no dataset needed)."""
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import average_precision_score

from dlc import data as D
from dlc import metrics as Mx
from dlc import mlp as P


@pytest.fixture
def flows():
    rng = np.random.default_rng(0)
    n = 6000
    ts = pd.Timestamp("2017-07-04 12:00") + pd.to_timedelta(np.sort(rng.integers(0, 6 * 3600, n)), unit="s")
    attack = np.where(rng.random(n) < 0.15, rng.choice(["DoS", "Scan", "Brute"], n), "BENIGN")
    df = pd.DataFrame({
        "Flow ID": [f"10.0.0.{i % 40}-10.0.0.99-{1000 + i % 300}-80-6" for i in range(n)],
        "Timestamp": ts,
        "Label": attack, "attack": attack, "y": (attack != "BENIGN").astype(np.int8),
        "capture": pd.Categorical(["Tuesday-WorkingHours"] * n, categories=D.CAPTURES, ordered=True),
        "f1": rng.lognormal(3, 2, n).astype(np.float32),
        "f2": rng.normal(0, 1, n).astype(np.float32),
    })
    df.loc[::97, "f1"] = np.inf
    df.loc[::89, "f2"] = np.nan
    return df


def test_sessions_and_groups_never_cross_splits(flows):
    df = D.add_groups(D.add_sessions(flows))
    split, _seed, table = D.choose_split(df, seeds=range(20))
    df["split"] = split
    assert df["split"].notna().all()
    assert (df.groupby("group")["split"].nunique() == 1).all()
    assert (df.groupby("session")["split"].nunique() == 1).all()
    frac = df["split"].value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.15
    assert set(table.columns) >= {"score", "missing_cells", "size_dev"}


def test_deduplicate_drops_conflicts_and_copies(flows):
    df = pd.concat([flows, flows.iloc[:10]], ignore_index=True)
    df.loc[len(df) - 1, ["Label", "attack"]] = "CONFLICT"
    out, info = D.deduplicate(df, ["f1", "f2"])
    assert info["duplicate_rows_dropped"] >= 9
    assert info["conflicting_vectors"] == 1
    assert not out[["f1", "f2"]].duplicated().any()


def test_preprocessor_uses_train_statistics_only(flows):
    train, test = flows.iloc[:4000], flows.iloc[4000:].copy()
    pre = D.TrainOnlyPreprocessor(["f1", "f2"]).fit(train)
    med_before = pre.medians_.copy()
    test["f2"] = test["f2"] + 1000  # a shift in test must not move fitted statistics
    Xt = pre.transform(test)
    assert np.array_equal(pre.medians_, med_before)
    assert np.isfinite(Xt).all() and Xt.dtype == np.float32
    assert Xt[:, 1].mean() > 5  # the shift stays visible after transform (no re-centring on test)


def test_threshold_respects_fpr_budget():
    rng = np.random.default_rng(1)
    y = (rng.random(20000) < 0.1).astype(int)
    s = np.clip(y * 0.6 + rng.normal(0.2, 0.2, len(y)), 0, 1)
    thr, sweep = Mx.pick_threshold(y, s, fpr_budget=0.01)
    assert Mx.evaluate(y, s, thr)["fpr"] <= 0.01 + 1e-9
    assert {"precision", "recall", "fpr", "f1"} <= set(sweep.columns)


def test_mlp_trains_and_restores_best_checkpoint():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(3000, 8)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 1.2).astype(np.int8)
    model, hist, _ = P.train_mlp(X[:2400], y[:2400], X[2400:], y[2400:], max_epochs=4, patience=2, batch=256)
    assert P.count_params(model) > 0
    best = max(h["val_pr_auc"] for h in hist)
    assert average_precision_score(y[2400:], P.predict_proba(model, X[2400:])) == pytest.approx(best, abs=1e-6)
    assert model(torch.zeros(2, 8)).shape == (2,)
