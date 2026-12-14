"""Loading, auditing and leakage-free splitting of CIC-IDS2017 (GeneratedLabelledFlows)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler

# Capture files in chronological order (Mon 3 Jul -> Fri 7 Jul 2017).
CAPTURES = [
    "Monday-WorkingHours",
    "Tuesday-WorkingHours",
    "Wednesday-workingHours",
    "Thursday-WorkingHours-Morning-WebAttacks",
    "Thursday-WorkingHours-Afternoon-Infilteration",
    "Friday-WorkingHours-Morning",
    "Friday-WorkingHours-Afternoon-PortScan",
    "Friday-WorkingHours-Afternoon-DDos",
]
# Whole capture held out from train/val/test and used only as the regime-shift slice.
SHIFT_CAPTURE = "Friday-WorkingHours-Afternoon-DDos"

# Identifiers / ordering fields: they name hosts, sockets or moments, not behaviour.
ID_COLS = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port", "Timestamp"]
META_COLS = ["Label", "attack", "y", "capture", "session", "group", "split", "vec_hash"]


def load_raw(raw_dir: str | Path) -> tuple[pd.DataFrame, dict]:
    """Read the 8 capture files, normalise labels and drop all-null padding rows.

    Memory-lean: features are stored as float32 and each feature vector is
    hashed *at that precision* — exactly what the models receive — so two rows
    that differ only below float32 resolution count as duplicates (otherwise the
    same model input could sit in Train and Test). Host/port identifiers are
    profiled and dropped at load; Flow ID (category) and Timestamp are kept only
    for sessionisation and the split audit, never as model inputs."""
    frames, info = [], {}
    for name in CAPTURES:
        path = Path(raw_dir) / f"{name}.pcap_ISCX.csv.parquet"
        df = pd.read_parquet(path)
        df.columns = df.columns.str.strip()
        n = len(df)
        df = df.dropna(how="all")
        df = df[df["Label"].notna()]
        feats = [c for c in df.columns if c not in ID_COLS + META_COLS]
        info[name] = {"rows_file": n, "all_null_rows_dropped": n - len(df),
                      "n_src_ip": df["Source IP"].nunique(), "n_dst_ip": df["Destination IP"].nunique(),
                      "n_dst_port": df["Destination Port"].nunique()}
        df[feats] = df[feats].astype(np.float32)
        df["vec_hash"] = pd.util.hash_pandas_object(df[feats], index=False).to_numpy()
        df = df.drop(columns=["Source IP", "Destination IP", "Source Port", "Destination Port"])
        df["capture"] = name
        frames.append(df)
        del df
    df = pd.concat(frames, ignore_index=True)
    del frames
    df["Flow ID"] = df["Flow ID"].astype("category")
    # The web-attack labels use the cp1252 en dash (\x96); normalise to ASCII.
    df["Label"] = (df["Label"].astype(str).str.replace("\x96", "-", regex=False)
                   .str.replace(r"\s+", " ", regex=True).str.strip().astype("category"))
    df["attack"] = df["Label"]
    df["y"] = (df["Label"] != "BENIGN").astype(np.int8)
    df["capture"] = pd.Categorical(df["capture"], categories=CAPTURES, ordered=True)
    return df, info


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ID_COLS + META_COLS]


def audit_table(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Per-feature NaN / +Inf / -Inf / negative / unique counts and dominant-value share."""
    rows = []
    for c in feats:
        s = df[c]
        v = s.to_numpy(dtype=np.float64)
        top_share = s.value_counts(dropna=False).iloc[0] / len(s)
        rows.append({
            "feature": c,
            "nan": int(np.isnan(v).sum()),
            "pos_inf": int(np.isposinf(v).sum()),
            "neg_inf": int(np.isneginf(v).sum()),
            "negative": int((v < 0).sum()),
            "n_unique": int(s.nunique(dropna=False)),
            "top_value_share": float(top_share),
        })
    return pd.DataFrame(rows).set_index("feature")


def duplicate_columns(df: pd.DataFrame, feats: list[str]) -> list[tuple[str, str]]:
    """Pairs (kept, duplicate) of columns whose values are identical row-for-row."""
    seen: dict[int, list[str]] = {}
    pairs = []
    for c in feats:
        h = int(pd.util.hash_pandas_object(df[c], index=False).sum())
        for other in seen.get(h, []):
            if df[c].equals(df[other]):
                pairs.append((other, c))
                break
        else:
            seen.setdefault(h, []).append(c)
    return pairs


def deduplicate(df: pd.DataFrame, feats: list[str]) -> tuple[pd.DataFrame, dict]:
    """Drop feature vectors that carry conflicting labels, then keep the first
    (chronologically earliest) copy of every remaining duplicate vector."""
    key = df["vec_hash"] if "vec_hash" in df else pd.util.hash_pandas_object(df[feats], index=False)
    n_labels = df.groupby(key)["Label"].transform("nunique")
    conflict = n_labels > 1
    dup = key.duplicated() & ~conflict
    out = df[~conflict & ~dup].drop(columns="vec_hash", errors="ignore")
    return out, {"conflicting_label_rows": int(conflict.sum()),
                 "conflicting_vectors": int(key[conflict].nunique()),
                 "duplicate_rows_dropped": int(dup.sum()),
                 "rows_after": len(out)}


def add_sessions(df: pd.DataFrame, timeout_s: int = 120) -> pd.DataFrame:
    """Session key: same capture + Flow ID, split when the gap exceeds the
    CICFlowMeter flow timeout (120 s). Long flows that CICFlowMeter cut into
    several records therefore share one session id."""
    order = np.lexsort((df["Timestamp"].values, df["Flow ID"].values, df["capture"].cat.codes.values))
    fid = df["Flow ID"].values[order]
    cap = df["capture"].cat.codes.values[order]
    ts = df["Timestamp"].values[order]
    gap = (ts[1:] - ts[:-1]).astype("timedelta64[s]").astype(np.int64)
    cont = (fid[1:] == fid[:-1]) & (cap[1:] == cap[:-1]) & (gap <= timeout_s)
    sid_sorted = np.cumsum(np.r_[True, ~cont])
    sid = np.empty(len(df), dtype=np.int64)
    sid[order] = sid_sorted
    df["session"] = sid
    return df


def add_groups(df: pd.DataFrame, window: str = "5min") -> pd.DataFrame:
    """Split group = capture file + 5-minute window in which the session starts.

    Every row of a session inherits the window of the session's first record, so
    a session can never straddle two splits."""
    start = df.groupby("session")["Timestamp"].transform("min")
    w = start.dt.floor(window).dt.strftime("%Y%m%d-%H%M")
    df["group"] = df["capture"].astype(str) + "|" + w
    return df


SPLITS = ("train", "val", "test")
TARGET = np.array([0.70, 0.15, 0.15])


def group_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per group: size and stratum (dominant attack type, else BENIGN)."""
    att = df[df["y"] == 1].groupby(["group", "attack"]).size()
    dominant = att.sort_values().groupby(level="group").tail(1).reset_index(level="attack")["attack"]
    g = df.groupby("group").size().rename("rows").to_frame()
    g["stratum"] = dominant.reindex(g.index).fillna("BENIGN")
    return g


def group_assignment(gt: pd.DataFrame, seed: int) -> pd.Series:
    """Assign whole time-window groups to train/val/test (~70/15/15).

    Rows are never shuffled individually: every row of a 5-minute capture window
    (and hence every session) lands in the same split. Inside each stratum the
    groups are visited in a seeded random order and each goes to the split with
    the largest row deficit against the 70/15/15 target.
    """
    rng = np.random.default_rng(seed)
    assign = {}
    for _, sub in gt.groupby("stratum"):
        target = TARGET * sub["rows"].sum()
        filled = np.zeros(3)
        for g in rng.permutation(sub.index.to_numpy()):
            k = int(np.argmax(target - filled))
            assign[g] = SPLITS[k]
            filled[k] += sub.at[g, "rows"]
    return pd.Series(assign, name="split")


def split_score(ga: pd.DataFrame, group_split: pd.Series) -> dict:
    """Label-only quality score of a candidate split (lower is better).

    `ga` is the group x attack count table. Penalises attack types missing from a
    split they could reach (types present in >= 3 groups), types missing from
    Train, per-type share deviation from 70/15/15 and overall size deviation.
    Uses labels only, never model outputs, so choosing a split with it leaks nothing."""
    ct = ga.groupby(group_split.reindex(ga.index).values).sum().T.reindex(columns=list(SPLITS), fill_value=0)
    frac = ct.sum() / ct.values.sum()
    dev = float(np.abs(frac.values - TARGET).sum())
    reachable = (ga > 0).sum()
    reachable = reachable[reachable >= 3].index
    share = ct.loc[reachable].div(ct.loc[reachable].sum(axis=1), axis=0)
    class_dev = float(np.abs(share.values - TARGET).sum(axis=1).mean())
    missing = int((ct.loc[reachable] == 0).sum().sum())
    missing_train = int((ct["train"] == 0).sum())
    return {"score": 10 * missing + 10 * missing_train + 20 * dev + 5 * class_dev,
            "missing_cells": missing, "missing_train": missing_train,
            "size_dev": dev, "class_share_dev": class_dev}


def choose_split(df: pd.DataFrame, seeds=range(300)) -> tuple[pd.Series, int, pd.DataFrame]:
    """Try several group-assignment seeds and keep the best label-only score."""
    gt = group_table(df)
    ga = df.groupby(["group", "attack"]).size().unstack(fill_value=0)
    rows, best = [], None
    for s in seeds:
        gs = group_assignment(gt, s)
        sc = split_score(ga, gs) | {"seed": s}
        rows.append(sc)
        if best is None or sc["score"] < best[1]["score"]:
            best = (gs, sc)
    split = df["group"].map(best[0]).rename("split")
    return split, best[1]["seed"], pd.DataFrame(rows).set_index("seed")


class TrainOnlyPreprocessor(BaseEstimator, TransformerMixin):
    """±Inf -> NaN, per-column median imputation, signed log1p, RobustScaler.

    Every statistic (medians, scaler centre/IQR) is learned in `fit`, which is
    only ever called on Train. Works column-by-column in float32 so the full
    CIC-IDS2017 train matrix fits in a few GB of RAM (SimpleImputer's masked
    median needs several float64 copies)."""

    def __init__(self, features: list[str]):
        self.features = features

    def _impute_log(self, df: pd.DataFrame) -> np.ndarray:
        X = np.empty((len(df), len(self.features)), dtype=np.float32)
        for j, c in enumerate(self.features):
            v = df[c].to_numpy(dtype=np.float32, copy=True)
            bad = ~np.isfinite(v)
            v[bad] = self.medians_[j]
            X[:, j] = np.sign(v) * np.log1p(np.abs(v))
        return X

    def fit(self, df: pd.DataFrame, y=None):
        med = []
        for c in self.features:
            v = df[c].to_numpy(dtype=np.float32)
            med.append(np.median(v[np.isfinite(v)]))
        self.medians_ = np.array(med, dtype=np.float32)
        self.scaler_ = RobustScaler(copy=False).fit(self._impute_log(df))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = self.scaler_.transform(self._impute_log(df))
        return np.clip(X, -50, 50).astype(np.float32, copy=False)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.features)
