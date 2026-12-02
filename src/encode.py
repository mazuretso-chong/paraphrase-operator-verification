"""Encode every distinct sentence of every corpus with every encoder.

Output: embeddings/<encoder>__<corpus>.npy (float32, unit length) and embeddings/<corpus>_sentences.txt
(one sentence per line in the row order of the matrix). Existing files are skipped.
Usage: python encode.py [encoder ...]
"""
import os
import sys
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

import common as cm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sentences(corpus):
    path = os.path.join(cm.EMB, f"{corpus}_sentences.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read().split("\n")
    found = []
    for split in ("train", "test"):
        df = cm.pairs(corpus, split)
        found += df.s1.tolist() + df.s2.tolist()
    unique = sorted(set(found))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(unique))
    return unique


def main(only=None):
    os.makedirs(cm.EMB, exist_ok=True)
    for key, (name, prefix) in cm.ENCODERS.items():
        if only and key not in only:
            continue
        model = None
        for corpus in cm.CORPORA:
            out = os.path.join(cm.EMB, f"{key}__{corpus}.npy")
            sents = sentences(corpus)
            if os.path.exists(out):
                continue
            if model is None:
                model = SentenceTransformer(name, device=DEVICE)
                model.max_seq_length = 128
            t0 = time.time()
            order = np.argsort([len(s) for s in sents])  # batches of similar length are faster
            vectors = model.encode([prefix + sents[i] for i in order], batch_size=64, normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False)
            full = np.empty_like(vectors)
            full[order] = vectors
            np.save(out + ".tmp.npy", full.astype(np.float32))
            os.replace(out + ".tmp.npy", out)
            print(f"{key} {corpus} n={len(sents)} dim={full.shape[1]} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
