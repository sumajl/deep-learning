"""Score new data with the saved detectors.

    python predict.py input.csv output.csv

A CSV with a column `url` goes to the character CNN; a CSV with a column `events`
(for example "E5 E22 E5 E11") goes to the LSTM. The output has the same rows plus
`score` (0 to 1) and `alert` (1 when score >= the threshold chosen on validation).
URLs are treated as text only: nothing is ever opened or resolved.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

MODELS = Path(__file__).resolve().parent / "models"


class CharCNN(nn.Module):
    """Embedding -> Conv1d(kernel 5, 128 filters) -> ReLU -> global max pooling -> dropout -> 1 logit."""

    def __init__(self, vocab_size, emb=32, filters=128, kernel=5, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, filters, kernel)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(filters, 1)

    def forward(self, x, lengths=None):          # x: (batch, L) of character indices
        h = self.embedding(x).transpose(1, 2)    # (batch, 32, L)
        h = torch.relu(self.conv(h))             # (batch, 128, L - 4)
        h = h.max(dim=2).values                  # (batch, 128): strongest match of every filter
        return self.out(self.dropout(h)).squeeze(1)


class LogLSTM(nn.Module):
    """Embedding -> LSTM(64), packed -> last hidden state -> 1 logit."""

    def __init__(self, vocab_size, emb=16, hidden=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.embedding(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)            # h: (1, batch, 64), the state after the last real event
        return self.out(h[-1]).squeeze(1)


def encode(sequences, vocab, max_len):
    """Turn sequences of tokens into a padded index matrix (0 = padding, 1 = unknown) and their lengths."""
    x = np.zeros((len(sequences), max_len), dtype=np.int64)
    lengths = np.ones(len(sequences), dtype=np.int64)
    for i, seq in enumerate(sequences):
        ids = [vocab.get(token, 1) for token in seq[:max_len]] or [1]
        x[i, : len(ids)] = ids
        lengths[i] = len(ids)
    return torch.from_numpy(x), torch.from_numpy(lengths)


@torch.no_grad()
def score_sequences(model, sequences, vocab, max_len, batch=4096):
    """Probability of the positive class for every sequence."""
    model.eval()
    device = next(model.parameters()).device
    scores = []
    for i in range(0, len(sequences), batch):
        x, lengths = encode(sequences[i:i + batch], vocab, max_len)
        scores.append(torch.sigmoid(model(x.to(device), lengths)).cpu().numpy())
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)


def load_detector(kind):
    """kind is 'url' or 'events'. Returns (model, checkpoint)."""
    name, cls = {"url": ("char_cnn.pt", CharCNN), "events": ("log_lstm.pt", LogLSTM)}[kind]
    ckpt = torch.load(MODELS / name, map_location="cpu", weights_only=True)
    model = cls(len(ckpt["vocab"]) + 2)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def predict(df):
    """Return a copy of df with the columns score and alert added."""
    columns = {str(c).strip().lower(): c for c in df.columns}
    kind = next((k for k in ("url", "events") if k in columns), None)
    if kind is None:
        raise SystemExit(f"The CSV needs a column 'url' or 'events'. Found: {list(df.columns)}")
    text = df[columns[kind]].fillna("").astype(str).str.strip()
    # "[E5,E22]", "E5,E22" and "E5 E22" are all accepted.
    sequences = text.tolist() if kind == "url" else [re.findall(r"E\d+", t.upper()) for t in text]
    model, ckpt = load_detector(kind)
    out = df.copy()
    out["score"] = score_sequences(model, sequences, ckpt["vocab"], ckpt["max_len"])
    out["alert"] = (out["score"] >= ckpt["threshold"]).astype(int)
    out.attrs.update(kind=kind, threshold=ckpt["threshold"])
    return out


def main():
    parser = argparse.ArgumentParser(description="Score URLs (column url) or log sequences (column events).")
    parser.add_argument("input", help="CSV with a column url or events")
    parser.add_argument("output", help="where to write the scored CSV")
    args = parser.parse_args()
    out = predict(pd.read_csv(args.input, encoding="utf-8-sig"))
    out.to_csv(args.output, index=False)
    model = {"url": "character CNN", "events": "LSTM"}[out.attrs["kind"]]
    print(f"{model}, threshold {out.attrs['threshold']:.4f}: {len(out)} rows, {int(out['alert'].sum())} alerts "
          f"-> {args.output}")


if __name__ == "__main__":
    main()
