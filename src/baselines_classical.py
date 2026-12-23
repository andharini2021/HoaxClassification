"""Baseline klasik: Naive Bayes (BoW dan TF-IDF), Logistic Regression, Linear SVM.

Split sama dengan notebook utama (70/15/15, stratified, random_state=seed).
Seed 42 = split yang dipakai pada model IndoBERT-LSTM; seed 0-3 = split acak tambahan.
Pengaturan model ditetapkan di muka dan TIDAK dituning.

Pakai:  python src/baselines_classical.py --data Dataset/final_dataset.csv --out results/baselines_classical.csv
"""
import argparse
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

MODELS = {
    "MultinomialNB (BoW 1g)": (lambda: CountVectorizer(min_df=2), lambda: MultinomialNB(alpha=1.0)),
    "MultinomialNB (TF-IDF 1-2g)": (lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), lambda: MultinomialNB(alpha=0.1)),
    "Logistic Regression (TF-IDF 1-2g)": (lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), lambda: LogisticRegression(C=10, max_iter=2000)),
    "Linear SVM (TF-IDF 1-2g)": (lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), lambda: LinearSVC(C=1.0)),
}


def split(df, seed):
    tr, tmp = train_test_split(df, test_size=0.3, random_state=seed, stratify=df["label"])
    va, te = train_test_split(tmp, test_size=0.5, random_state=seed, stratify=tmp["label"])
    return tr, va, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Dataset/final_dataset.csv")
    ap.add_argument("--out", default="results/baselines_classical.csv")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2, 3])
    a = ap.parse_args()
    df = pd.read_csv(a.data)[["clean_text", "label"]].dropna()
    df["clean_text"] = df["clean_text"].astype(str)
    rows = []
    for seed in a.seeds:
        tr, va, te = split(df, seed)
        for name, (mk_vec, mk_clf) in MODELS.items():
            vec = mk_vec()
            Xtr = vec.fit_transform(tr["clean_text"])
            clf = mk_clf().fit(Xtr, tr["label"])
            pv = clf.predict(vec.transform(va["clean_text"]))
            pt = clf.predict(vec.transform(te["clean_text"]))
            yt = te["label"].values
            rows.append(dict(
                seed=seed, model=name,
                val_acc=accuracy_score(va["label"], pv),
                test_acc=accuracy_score(yt, pt),
                test_f1w=f1_score(yt, pt, average="weighted"),
                hoax_P=precision_score(yt, pt), hoax_R=recall_score(yt, pt),
                errors=int((pt != yt).sum()),
            ))
            print(seed, name, round(rows[-1]["test_acc"], 4), rows[-1]["errors"], flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(a.out, index=False)
    print(R.groupby("model")["test_acc"].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()
