"""Analisis petunjuk sumber (source cue): seberapa jauh label bisa ditebak dari panjang teks
dan kata-kata gaya penulisan, tanpa memahami isi.

Keluaran: results/source_cue_analysis.txt
Pakai:  python src/source_cue_analysis.py --data Dataset/final_dataset.csv --out results/source_cue_analysis.txt
"""
import argparse

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="Dataset/final_dataset.csv")
ap.add_argument("--out", default="results/source_cue_analysis.txt")
a = ap.parse_args()

df = pd.read_csv(a.data)[["clean_text", "label"]].dropna()
df["clean_text"] = df["clean_text"].astype(str)
tr, tmp = train_test_split(df, test_size=0.3, random_state=42, stratify=df["label"])
va, te = train_test_split(tmp, test_size=0.5, random_state=42, stratify=tmp["label"])

lines = []
P = lambda s: (print(s), lines.append(s))
P(f"n train/val/test = {len(tr)}/{len(va)}/{len(te)}; hoax share (label=1) = {df.label.mean():.4f}")

# 1) Pohon keputusan hanya dari panjang teks
for name, f in (("jumlah kata", lambda s: s.str.split().str.len()),
                ("jumlah karakter", lambda s: s.str.len())):
    for depth in (1, 2, 3, 5, None):
        m = DecisionTreeClassifier(max_depth=depth, random_state=42)
        m.fit(f(tr.clean_text).values.reshape(-1, 1), tr.label)
        acc = (m.predict(f(te.clean_text).values.reshape(-1, 1)) == te.label.values).mean()
        P(f"pohon keputusan, fitur tunggal = {name}, max_depth={depth}: akurasi uji = {acc:.4f}")

# 2) Frekuensi kata (proporsi dokumen yang memuat kata) per kelas, di seluruh data
words = ["facebook", "yg", "utk", "arsip", "ujar", "kompas", "antara", "detik", "https", "hoaks", "hoax"]
hx, vd = df[df.label == 1].clean_text, df[df.label == 0].clean_text
P("\nproporsi dokumen yang memuat kata (batas kata, regex \\b), hoax vs valid:")
for w in words:
    ph = hx.str.contains(r"\b" + w + r"\b").mean()
    pv = vd.str.contains(r"\b" + w + r"\b").mean()
    P(f"  {w:10s} hoax {ph*100:6.2f}%   valid {pv*100:6.2f}%")
open(a.out, "w").write("\n".join(lines) + "\n")
