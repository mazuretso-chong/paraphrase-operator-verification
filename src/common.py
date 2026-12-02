"""Shared definitions: paths, maps of the nested family, the orthogonal factor and its descriptors."""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
EMB = os.path.join(ROOT, "embeddings")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

SEED = 20261129
CORPORA = ["mrpc", "pit", "paws", "qqp"]
# key: (Hugging Face identifier, prefix added to every sentence)
ENCODERS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
    "bge": ("BAAI/bge-small-en-v1.5", ""),
    "e5": ("intfloat/multilingual-e5-small", "query: "),
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", ""),
}
MODELS = list(ENCODERS)
MAPS = ["identity", "translation", "shrink", "orth", "orth_scale", "affine", "affine_id"]
ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


class Map:
    """f(x) = mu_y + (x - mu_x) W^T. W is None for the identity and a scalar for isotropic shrinkage."""

    def __init__(self, mu_x, mu_y, W):
        self.mu_x, self.mu_y, self.W = mu_x, mu_y, W

    def __call__(self, X):
        if self.W is None:
            return X - self.mu_x + self.mu_y
        if np.isscalar(self.W):
            return (X - self.mu_x) * self.W + self.mu_y
        return (X - self.mu_x) @ self.W.T + self.mu_y


def procrustes(Xc, Yc):
    """Orthogonal R minimising ||Xc R^T - Yc||_F and the optimal isotropic scale."""
    U, S, Vt = np.linalg.svd(Yc.T @ Xc)
    return U @ Vt, float(S.sum() / (Xc ** 2).sum())


def ridge(Xc, Yc, alpha, target=0.0):
    """argmin_W ||Yc - Xc W^T||^2 + lam ||W - target I||^2 with lam = alpha tr(Xc^T Xc) / d."""
    G = Xc.T @ Xc
    d = G.shape[0]
    lam = alpha * np.trace(G) / d
    return np.linalg.solve(G + lam * np.eye(d), Xc.T @ Yc + lam * target * np.eye(d)).T


def fit_maps(X, Y, rng):
    """Fit the nested family. The ridge weight is chosen on an inner 80/20 split of the pairs."""
    d = X.shape[1]
    zero = np.zeros(d)
    mu_x, mu_y = X.mean(0), Y.mean(0)
    Xc, Yc = X - mu_x, Y - mu_y
    maps = {"identity": Map(zero, zero, None), "translation": Map(mu_x, mu_y, None)}
    maps["shrink"] = Map(mu_x, mu_y, float((Xc * Yc).sum() / (Xc ** 2).sum()))
    R, s = procrustes(Xc, Yc)
    maps["orth"] = Map(mu_x, mu_y, R)
    maps["orth_scale"] = Map(mu_x, mu_y, s * R)

    idx = rng.permutation(len(X))
    cut = int(0.8 * len(X))
    tr, va = idx[:cut], idx[cut:]
    mx, my = X[tr].mean(0), Y[tr].mean(0)
    A, B = X[tr] - mx, Y[tr] - my
    # "affine" is regularised towards zero, "affine_id" towards the identity
    for name, target in (("affine", 0.0), ("affine_id", 1.0)):
        best, best_err = None, np.inf
        for alpha in ALPHAS:
            W = ridge(A, B, alpha, target)
            err = ((Y[va] - ((X[va] - mx) @ W.T + my)) ** 2).sum()
            if err < best_err:
                best, best_err = alpha, err
        maps[name] = Map(mu_x, mu_y, ridge(Xc, Yc, best, target))
        maps[name].alpha = best
    return maps


def r2(f, X, Y):
    """Held-out coefficient of determination (1: perfect, 0: predicting the mean of Y)."""
    return float(1.0 - ((Y - f(X)) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def action_angle(R, Xc):
    """Mean angle, in degrees, by which R turns the rows of Xc."""
    num = np.einsum("ij,ij->i", Xc, Xc @ R.T)
    den = np.einsum("ij,ij->i", Xc, Xc)
    return float(np.degrees(np.arccos(np.clip(num / den, -1, 1))).mean())


def rotation_stats(R, Xc):
    """Descriptors of an orthogonal factor R; Xc are centred held-out source vectors."""
    d = R.shape[0]
    eig = np.abs(np.degrees(np.angle(np.linalg.eigvals(R))))
    trace_arg = (np.trace(R) - d + 2) / 2
    return {
        "action_angle": action_angle(R, Xc),
        "eig_angle_mean": float(eig.mean()),
        "eig_angle_median": float(np.median(eig)),
        "eig_angle_rms": float(np.sqrt((eig ** 2).mean())),
        "share_gt90": float((eig > 90).mean()),
        "det_sign": int(np.sign(np.linalg.det(R))),
        "trace": float(np.trace(R)),
        # single-plane formula arccos((tr R - d + 2) / 2); the argument is clipped to [-1, 1]
        "trace_angle": float(np.degrees(np.arccos(np.clip(trace_arg, -1, 1)))),
    }


def auc(score, y):
    """Area under the ROC curve from average ranks."""
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    position = np.arange(1, len(score) + 1, dtype=float)
    _, inv, cnt = np.unique(score[order], return_inverse=True, return_counts=True)
    ranks[order] = (np.bincount(inv, weights=position) / cnt)[inv]
    n1 = y.sum()
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pairs(corpus, split):
    """Table of pairs with columns s1, s2, label."""
    return pd.read_csv(os.path.join(DATA, f"{corpus}_{split}.tsv"), sep="\t", keep_default_na=False)


def load(model, corpus):
    """Embeddings of both sentences and labels for the training and the held-out split."""
    with open(os.path.join(EMB, f"{corpus}_sentences.txt"), encoding="utf-8") as f:
        row = {s: i for i, s in enumerate(f.read().split("\n"))}
    E = np.load(os.path.join(EMB, f"{model}__{corpus}.npy")).astype(np.float64)
    out = {}
    for split in ("train", "test"):
        df = pairs(corpus, split)
        out[split] = (E[[row[s] for s in df.s1]], E[[row[s] for s in df.s2]], df.label.to_numpy().astype(int))
    return out


def group_members(groups):
    """Row indices of every group (pairs that share a source sentence)."""
    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    return np.split(order, np.cumsum(np.bincount(inverse))[:-1])


def group_resample(members, rng):
    """Bootstrap resample of whole groups; returns row indices."""
    return np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])


def live_columns(X, tol=1e-6):
    """Coordinates that are not numerically constant."""
    return X.std(0) > tol
