"""Baseline LSTM tanpa BERT: embedding kata 128-dim dilatih dari nol + satu LSTM 128 unit.

Pengaturan (ditetapkan di muka): kosakata <= 30.000 kata dari data latih (frekuensi >= 2),
dropout 0.3, Adam lr 1e-3, batch 64, maksimal 10 epoch; epoch dengan F1 tertimbang validasi
terbaik dipakai untuk skor uji. LSTM membaca panjang urutan sebenarnya (pack_padded_sequence).
Split = seed 42 (sama dengan notebook utama); seed pada argumen --seeds hanya mengubah inisialisasi
dan pengacakan batch.

Pakai:  python src/baseline_lstm_scratch.py --data Dataset/final_dataset.csv --out results/baseline_lstm_scratch.csv
"""
import argparse
import collections
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

MAXLEN = 128  # sama dengan batas token IndoBERT agar perbandingan adil


def encode(texts, vocab):
    seqs = [[vocab.get(w, 1) for w in t.split()][:MAXLEN] or [1] for t in texts]
    L = torch.tensor([len(s) for s in seqs])
    X = torch.zeros(len(seqs), MAXLEN, dtype=torch.long)
    for i, s in enumerate(seqs):
        X[i, : len(s)] = torch.tensor(s)
    return X, L


class Net(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V, 128, padding_idx=0)
        self.lstm = nn.LSTM(128, 128, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 2)

    def forward(self, x, ln):
        p = nn.utils.rnn.pack_padded_sequence(self.emb(x), ln.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(p)
        return self.fc(self.drop(h[-1]))


def predict(m, X, L):
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            out.append(m(X[i : i + 512], L[i : i + 512]).argmax(1))
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Dataset/final_dataset.csv")
    ap.add_argument("--out", default="results/baseline_lstm_scratch.csv")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    df = pd.read_csv(a.data)[["clean_text", "label"]].dropna()
    df["clean_text"] = df["clean_text"].astype(str)
    tr, tmp = train_test_split(df, test_size=0.3, random_state=42, stratify=df["label"])
    va, te = train_test_split(tmp, test_size=0.5, random_state=42, stratify=tmp["label"])
    cnt = collections.Counter(w for t in tr["clean_text"] for w in t.split())
    words = [w for w, c in cnt.most_common(30000) if c >= 2]
    vocab = {w: i + 2 for i, w in enumerate(words)}  # 0 = PAD, 1 = UNK
    Xtr, Ltr = encode(tr["clean_text"], vocab)
    Xva, Lva = encode(va["clean_text"], vocab)
    Xte, Lte = encode(te["clean_text"], vocab)
    ytr = torch.tensor(tr["label"].values)
    yva, yte = va["label"].values, te["label"].values
    rows = []
    for seed in a.seeds:
        t0 = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        m = Net(len(vocab) + 2)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(seed)
        best, best_state, best_ep = -1, None, 0
        for ep in range(1, a.epochs + 1):
            m.train()
            perm = torch.randperm(len(Xtr), generator=g)
            for i in range(0, len(perm), 64):
                b = perm[i : i + 64]
                opt.zero_grad()
                nn.functional.cross_entropy(m(Xtr[b], Ltr[b]), ytr[b]).backward()
                opt.step()
            f1 = f1_score(yva, predict(m, Xva, Lva), average="weighted")
            if f1 > best:
                best, best_state, best_ep = f1, copy.deepcopy(m.state_dict()), ep
        m.load_state_dict(best_state)
        pt = predict(m, Xte, Lte)
        rows.append(dict(seed=seed, best_epoch=best_ep, val_f1w=best,
                         test_acc=(pt == yte).mean(), test_f1w=f1_score(yte, pt, average="weighted"),
                         errors=int((pt != yte).sum()), secs=time.time() - t0))
        print(rows[-1], flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(a.out, index=False)
    print(R[["test_acc", "test_f1w", "errors"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()
