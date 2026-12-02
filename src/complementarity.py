"""Does the residual of the operator add information to cosine similarity?

Two logistic regressions are compared on the test pairs: one on cosine similarity alone and one on cosine
similarity together with the residual of the operator (ridge affine map, and the map regularised towards the
identity). The residuals of the training pairs are computed out of fold: the pairs are divided into five folds
without common source sentences, and the operator applied to a fold is fitted on the paraphrase pairs of the
other four. The difference in AUC is reported with a 95 % paired bootstrap interval over groups of test pairs
that share a source sentence.
Output: results/complementarity.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import common as cm

FOLDS = 5
RESAMPLES = 500
OPERATORS = ("affine", "affine_id")


def residuals(maps, A, B):
    return np.column_stack([np.linalg.norm(B - maps[name](A), axis=1) for name in OPERATORS])


def test_scores(train_features, labels, test_features):
    mean, std = train_features.mean(0), train_features.std(0)
    clf = LogisticRegression(C=1.0, max_iter=2000).fit((train_features - mean) / std, labels)
    return clf.decision_function((test_features - mean) / std)


def analyse(model, corpus):
    rng = np.random.default_rng([cm.SEED, 5])
    D = cm.load(model, corpus)
    X1, X2, y = D["train"]
    T1, T2, ty = D["test"]
    groups = pd.factorize(cm.pairs(corpus, "train").s1)[0]
    fold = (rng.permutation(groups.max() + 1) % FOLDS)[groups]

    train_resid = np.empty((len(y), len(OPERATORS)))
    for k in range(FOLDS):
        fit_on = (fold != k) & (y == 1)
        maps = cm.fit_maps(X1[fit_on], X2[fit_on], rng)
        train_resid[fold == k] = residuals(maps, X1[fold == k], X2[fold == k])
    maps = cm.fit_maps(X1[y == 1], X2[y == 1], rng)
    test_resid = residuals(maps, T1, T2)
    train_cos = np.einsum("ij,ij->i", X1, X2)[:, None]
    test_cos = np.einsum("ij,ij->i", T1, T2)[:, None]

    base = test_scores(train_cos, y, test_cos)
    members = cm.group_members(pd.factorize(cm.pairs(corpus, "test").s1)[0])
    rows = []
    for j, name in enumerate(OPERATORS):
        joint = test_scores(np.hstack([train_cos, train_resid[:, [j]]]), y, np.hstack([test_cos, test_resid[:, [j]]]))
        boot_rng = np.random.default_rng([cm.SEED, 6])
        diffs = []
        for _ in range(RESAMPLES):
            idx = cm.group_resample(members, boot_rng)
            if ty[idx].min() == ty[idx].max():
                continue
            diffs.append(cm.auc(joint[idx], ty[idx]) - cm.auc(base[idx], ty[idx]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append(dict(model=model, corpus=corpus, operator=name, auc_cosine=cm.auc(base, ty),
                         auc_cosine_residual=cm.auc(joint, ty), diff=cm.auc(joint, ty) - cm.auc(base, ty),
                         diff_lo=float(lo), diff_hi=float(hi)))
    return rows


def main():
    rows = []
    for model in cm.MODELS:
        for corpus in cm.CORPORA:
            rows += analyse(model, corpus)
            print(model, corpus, ["%+.4f" % r["diff"] for r in rows[-2:]], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(cm.RES, "complementarity.csv"), index=False)


if __name__ == "__main__":
    main()
