"""Download the four paraphrase corpora and store them as uniform tables of pairs.

Output: data/<corpus>_{train,test}.tsv with columns s1, s2, label (1: paraphrase).
  MRPC      GLUE version, training and validation parts.
  PIT-2015  official training and development parts; a pair is a paraphrase with at least three of five
            votes, a non-paraphrase with at most one, and pairs with two votes are discarded.
  PAWS      labelled part built from Wikipedia ("labeled_final"), random samples of 10,000 and 4,000 pairs.
  QQP       GLUE version, random samples of 12,000 and 4,000 pairs.
"""
import os
import re
import urllib.request

import numpy as np
import pandas as pd
from datasets import load_dataset

import common as cm

PIT_URL = "https://raw.githubusercontent.com/geom-xai/Li-Affine-Paraphrase-Geometry/HEAD/DataSet%20PIT-2015/"
rng = np.random.default_rng(cm.SEED)


def save(name, split, df):
    df = df[["s1", "s2", "label"]].copy()
    for col in ("s1", "s2"):
        df[col] = df[col].astype(str).str.replace(r"[\t\r\n]+", " ", regex=True).str.strip()
    df = df[(df.s1.str.len() > 0) & (df.s2.str.len() > 0)]
    df.to_csv(os.path.join(cm.DATA, f"{name}_{split}.tsv"), sep="\t", index=False)
    print(f"{name:5s} {split:5s} pairs={len(df):6d} paraphrases={int(df.label.sum()):6d}")


def sample(df, n):
    if len(df) <= n:
        return df
    return df.iloc[np.sort(rng.choice(len(df), size=n, replace=False))]


def pit2015():
    for split, fname in (("train", "train.data"), ("test", "dev.data")):
        raw = urllib.request.urlopen(PIT_URL + fname, timeout=120).read().decode("utf-8", "replace")
        rows = []
        for line in raw.splitlines():
            parts = line.split("\t")
            if len(parts) < 5:
                continue
            votes = re.match(r"\((\d+),\s*(\d+)\)", parts[4].strip())
            if not votes:
                continue
            yes = int(votes.group(1))
            if yes >= 3:
                label = 1
            elif yes <= 1:
                label = 0
            else:
                continue
            rows.append((parts[2], parts[3], label))
        save("pit", split, pd.DataFrame(rows, columns=["s1", "s2", "label"]))


def huggingface():
    d = load_dataset("nyu-mll/glue", "mrpc")
    for split, key in (("train", "train"), ("test", "validation")):
        save("mrpc", split, d[key].to_pandas().rename(columns={"sentence1": "s1", "sentence2": "s2"}))
    d = load_dataset("google-research-datasets/paws", "labeled_final")
    for split, key, n in (("train", "train", 10000), ("test", "test", 4000)):
        save("paws", split, sample(d[key].to_pandas().rename(columns={"sentence1": "s1", "sentence2": "s2"}), n))
    d = load_dataset("nyu-mll/glue", "qqp")
    for split, key, n in (("train", "train", 12000), ("test", "validation", 4000)):
        save("qqp", split, sample(d[key].to_pandas().rename(columns={"question1": "s1", "question2": "s2"}), n))


if __name__ == "__main__":
    os.makedirs(cm.DATA, exist_ok=True)
    pit2015()
    huggingface()
