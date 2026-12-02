"""Nested family of maps on held-out pairs, the orthogonal factor against the number of pairs, residual scores.

For every encoder and corpus:
  1. the family is fitted under four pairing conditions (paraphrases, non-paraphrases, shuffled pairs,
     symmetrised paraphrases) with an equal number of training pairs, and evaluated by held-out R2;
  2. the maps fitted to paraphrase pairs are evaluated on test pairs in the given and in the reversed order;
  3. the orthogonal factor is refitted on bootstrap resamples and on subsets of growing size, for the real
     pairs and for reference pairs without rotation (shrinkage plus permuted residuals);
  4. residuals of the maps are compared with cosine similarity as paraphrase scores (AUC, paired bootstrap).

Output: results/fit.csv, rotation.csv, stability.csv, detector.csv.
Usage:  python nested_family.py            all encoders and corpora found in embeddings/
        python nested_family.py --selftest  check of the estimators on synthetic data
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import common as cm

SIZES = (250, 500, 1000, 2000, 4000)


def condition_pairs(X1, X2, y, cond, rng, n=None):
    P = np.flatnonzero(y == 1)
    N = np.flatnonzero(y == 0)
    if n is not None:
        P = rng.choice(P, size=min(n, len(P)), replace=False)
        N = rng.choice(N, size=min(n, len(N)), replace=False)
    if cond == "para":
        return X1[P], X2[P]
    if cond == "nonpara":
        return X1[N], X2[N]
    if cond == "shuffled":
        return X1[P], X2[rng.permutation(P)]
    if cond == "sym":
        return np.vstack([X1[P], X2[P]]), np.vstack([X2[P], X1[P]])
    raise ValueError(cond)


def pair_features(a, b):
    return np.hstack([np.abs(a - b), a * b])


def analyse(model, corpus):
    rng = np.random.default_rng(cm.SEED)
    D = cm.load(model, corpus)
    X1, X2, y = D["train"]
    T1, T2, ty = D["test"]
    n = int(min((y == 1).sum(), (y == 0).sum()))
    nt = int(min((ty == 1).sum(), (ty == 0).sum()))
    base = {"model": model, "corpus": corpus, "dim": X1.shape[1]}
    fit_rows, rot_rows, det_rows, size_rows = [], [], [], []
    fitted = {}

    # 1. nested family under four pairing conditions
    for cond in ("para", "nonpara", "shuffled", "sym"):
        A, B = condition_pairs(X1, X2, y, cond, rng, n)
        TA, TB = condition_pairs(T1, T2, ty, cond, rng, nt)
        maps = cm.fit_maps(A, B, rng)
        fitted[cond] = maps
        row = dict(base, condition=cond, n_train=len(A), n_test=len(TA),
                   mean_cos=float(np.einsum("ij,ij->i", TA, TB).mean()),
                   alpha=maps["affine"].alpha, alpha_id=maps["affine_id"].alpha)
        for name in cm.MAPS:
            row[name] = cm.r2(maps[name], TA, TB)
        fit_rows.append(row)
        rot_rows.append(dict(base, condition=cond, n_train=len(A),
                             **cm.rotation_stats(maps["orth"].W, TA - maps["orth"].mu_x)))

    # 2. direction of the pair
    P = ty == 1
    for name in ("orth_scale", "affine", "affine_id"):
        f = fitted["para"][name]
        fit_rows.append(dict(base, condition=f"direction:{name}", n_train=n, n_test=int(P.sum()),
                             given=cm.r2(f, T1[P], T2[P]), reversed=cm.r2(f, T2[P], T1[P])))

    # 3. orthogonal factor: bootstrap and number of pairs
    Pi = np.flatnonzero(y == 1)
    held_out = T1[P]
    for b in range(20):
        idx = rng.choice(Pi, size=len(Pi), replace=True)
        mx, my = X1[idx].mean(0), X2[idx].mean(0)
        R, _ = cm.procrustes(X1[idx] - mx, X2[idx] - my)
        size_rows.append(dict(base, kind="bootstrap", n=len(idx), rep=b, **cm.rotation_stats(R, held_out - mx)))
    for size in SIZES:
        if size > len(Pi):
            continue
        for rep in range(3):
            idx = rng.choice(Pi, size=size, replace=False)
            mx, my = X1[idx].mean(0), X2[idx].mean(0)
            R, _ = cm.procrustes(X1[idx] - mx, X2[idx] - my)
            size_rows.append(dict(base, kind="size", n=size, rep=rep,
                                  r2_orth=cm.r2(cm.Map(mx, my, R), T1[P], T2[P]),
                                  **cm.rotation_stats(R, held_out - mx)))

    # reference pairs without rotation: y = mu_y + c (x - mu_x) + residual of another pair
    shrink = cm.fit_maps(X1[Pi], X2[Pi], rng)["shrink"]
    eps = X2[Pi] - shrink(X1[Pi])
    for size in SIZES + (len(Pi),):
        if size > len(Pi):
            continue
        for rep in range(3):
            loc = rng.choice(len(Pi), size=size, replace=False)
            Xs = X1[Pi][loc]
            Ys = shrink(Xs) + eps[rng.permutation(loc)]
            mx = Xs.mean(0)
            R, _ = cm.procrustes(Xs - mx, Ys - Ys.mean(0))
            size_rows.append(dict(base, kind="reference", n=size, rep=rep, **cm.rotation_stats(R, held_out - mx)))
            if size == len(Pi):
                Yo = X2[Pi][loc]
                R, _ = cm.procrustes(Xs - mx, Yo - Yo.mean(0))
                size_rows.append(dict(base, kind="observed_full", n=size, rep=rep,
                                      **cm.rotation_stats(R, held_out - mx)))

    # 4. residual as a paraphrase score on the test pairs
    pos = y == 1
    maps = cm.fit_maps(X1[pos], X2[pos], rng)
    sym = cm.fit_maps(np.vstack([X1[pos], X2[pos]]), np.vstack([X2[pos], X1[pos]]), rng)
    scores = {"cosine": np.einsum("ij,ij->i", T1, T2)}
    for name in ("translation", "shrink", "orth_scale", "affine", "affine_id"):
        scores[f"resid_{name}"] = -np.linalg.norm(T2 - maps[name](T1), axis=1)
    scores["resid_affine_sym"] = -(np.linalg.norm(T2 - sym["affine"](T1), axis=1)
                                   + np.linalg.norm(T1 - sym["affine"](T2), axis=1)) / 2
    diff = X2[pos] - X1[pos]
    C = np.cov(np.vstack([diff, -diff]).T)
    C += np.eye(C.shape[0]) * np.trace(C) / C.shape[0]
    test_diff = T2 - T1
    scores["mahalanobis_diff"] = -np.sqrt(np.einsum("ij,jk,ik->i", test_diff, np.linalg.inv(C), test_diff))
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(pair_features(X1, X2), y)
    scores["supervised_logreg"] = clf.decision_function(pair_features(T1, T2))

    # paired bootstrap over groups of test pairs that share a source sentence
    aucs = {k: cm.auc(v, ty) for k, v in scores.items()}
    boot = {k: [] for k in scores}
    members = cm.group_members(pd.factorize(cm.pairs(corpus, "test").s1)[0])
    boot_rng = np.random.default_rng([cm.SEED, 4])
    for _ in range(500):
        idx = cm.group_resample(members, boot_rng)
        if ty[idx].min() == ty[idx].max():
            continue
        for k, v in scores.items():
            boot[k].append(cm.auc(v[idx], ty[idx]))
    for k in scores:
        d = np.array(boot[k]) - np.array(boot["cosine"])
        det_rows.append(dict(base, score=k, auc=aucs[k], diff_vs_cosine=aucs[k] - aucs["cosine"],
                             diff_lo=float(np.percentile(d, 2.5)), diff_hi=float(np.percentile(d, 97.5)),
                             n_test=len(ty)))
    return fit_rows, rot_rows, det_rows, size_rows


def selftest():
    rng = np.random.default_rng(1)
    d, n = 40, 3000
    X = rng.normal(size=(n, d))
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    Y = X @ Q.T + rng.normal(size=d) + 0.01 * rng.normal(size=(n, d))
    maps = cm.fit_maps(X[:2000], Y[:2000], rng)
    assert np.abs(maps["orth"].W - Q).max() < 0.01, "Procrustes does not recover the rotation"
    assert cm.r2(maps["orth"], X[2000:], Y[2000:]) > 0.999
    assert cm.r2(maps["affine"], X[2000:], Y[2000:]) > 0.99
    assert cm.rotation_stats(Q, X[2000:])["det_sign"] == int(np.sign(np.linalg.det(Q)))

    # for a rotation in a single plane the trace formula returns the rotation angle
    G = np.eye(d)
    a = np.radians(27.84)
    G[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    assert abs(cm.rotation_stats(G, X[2000:])["trace_angle"] - 27.84) < 1e-6

    # shuffled pairs: nothing beyond the mean can be predicted
    Ys = Y[rng.permutation(n)]
    shuffled = cm.fit_maps(X[:2000], Ys[:2000], rng)
    assert abs(cm.r2(shuffled["affine"], X[2000:], Ys[2000:])) < 0.05

    y = np.r_[np.ones(50), np.zeros(50)].astype(int)
    assert abs(cm.auc(np.r_[np.ones(50), np.zeros(50)], y) - 1) < 1e-12
    assert abs(cm.auc(np.zeros(100), y) - 0.5) < 1e-12
    print("selftest ok")


def main():
    # every finished (encoder, corpus) is stored at once, so an interrupted run continues where it stopped
    parts = os.path.join(cm.RES, "parts")
    os.makedirs(parts, exist_ok=True)
    names = ("fit", "rotation", "detector", "stability")
    collected = [[], [], [], []]
    for model in cm.MODELS:
        for corpus in cm.CORPORA:
            if not os.path.exists(os.path.join(cm.EMB, f"{model}__{corpus}.npy")):
                print("missing embeddings:", model, corpus)
                continue
            part = os.path.join(parts, f"{model}__{corpus}.json")
            if os.path.exists(part):
                with open(part, encoding="utf-8") as f:
                    res = json.load(f)
            else:
                t0 = time.time()
                res = dict(zip(names, analyse(model, corpus)))
                with open(part + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(res, f)
                os.replace(part + ".tmp", part)
                print(f"{model} {corpus} {time.time() - t0:.0f}s", flush=True)
            for acc, name in zip(collected, names):
                acc += res[name]
    for name, rows in zip(names, collected):
        pd.DataFrame(rows).to_csv(os.path.join(cm.RES, f"{name}.csv"), index=False)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
