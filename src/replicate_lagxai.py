"""Replication of the LAG-XAI estimator (arXiv:2604.06086, Algorithm 1) on PIT-2015 with all-mpnet-base-v2.

  grid       the published setting (r = 5, lambda_equiv = 1) for the published weights of the orthogonal
             regulariser and two larger ones;
  reference  the identity with translation and the orthogonal Procrustes factor alone;
  bootstrap  20 resamples of the training pairs at the published weight;
  no rotation  the same estimator applied to pairs generated as shrinkage plus permuted residuals.

The angle is the one of the original study: between the uncentred source embedding and the normalised
image of that embedding, evaluated on the first 500 training pairs and on held-out paraphrase pairs.
Output: results/lagxai_replication.csv
"""
import os

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes, polar, svd
from sklearn.decomposition import PCA

import common as cm

PUBLISHED_WEIGHT = 5000.0


def lagxai_operator(X, Xp, lam_equiv, lam_ortho, r, tau=1e-3):
    """Algorithm 1 of the original study: regularised normal equations solved by a truncated SVD."""
    X = np.asarray(X, np.float64)
    Xp = np.asarray(Xp, np.float64)
    m, n = X.shape
    mu_x = X.mean(0, keepdims=True)
    mu_xp = Xp.mean(0, keepdims=True)
    Xc, Xpc = X - mu_x, Xp - mu_xp
    pca = PCA(n_components=min(r, m - 1)).fit(Xpc - Xc)
    mu = mu_x.flatten()
    norm = np.sum(mu ** 2) + 1e-9
    lhs = Xc.T @ Xc
    rhs = Xpc.T @ Xc
    for component in pca.components_:
        J = np.outer(component, mu) / norm
        lhs += lam_equiv * (J.T @ J)
    prior, _ = orthogonal_procrustes(Xc, Xpc)
    lhs += lam_ortho * np.eye(n)
    rhs += lam_ortho * prior.T
    lhs += 1e-7 * np.eye(n)
    U, S, Vh = svd(lhs, full_matrices=False)
    S_inv = np.where(S > tau * S.max(), 1.0 / S, 0.0)
    A = rhs @ (Vh.T * S_inv) @ U.T
    t = (mu_xp - mu_x @ A.T).flatten()
    return A, t, prior.T


def original_angle(X, A, t):
    image = X @ A.T + t
    image /= np.linalg.norm(image, axis=1, keepdims=True) + 1e-9
    return float(np.degrees(np.arccos(np.clip((X * image).sum(1), -1, 1))).mean())


def profile(A):
    n = A.shape[0]
    R, _ = polar(A)
    sign, logdet = np.linalg.slogdet(A)
    return dict(trace_angle=float(np.degrees(np.arccos(np.clip((np.trace(R) - n + 2) / 2, -1, 1)))),
                deformation=float(np.abs(svd(A, compute_uv=False) - 1).mean()),
                det=float(sign * np.exp(logdet)))


def hybrid_auc(T1, T2, labels, A, t):
    image = T1 @ A.T + t
    image /= np.linalg.norm(image, axis=1, keepdims=True) + 1e-9
    return cm.auc((image * T2).sum(1), labels)


def main():
    rng = np.random.default_rng(cm.SEED)
    D = cm.load("mpnet", "pit")
    X1, X2, y = D["train"]
    T1, T2, ty = D["test"]
    pos = np.flatnonzero(y == 1)
    X, Y = X1[pos], X2[pos]
    held_out = T1[ty == 1]
    rows = []

    def describe(part, A, t, with_auc=True, **extra):
        row = dict(part=part, **extra)
        if with_auc:
            row["auc"] = hybrid_auc(T1, T2, ty, A, t)
        row.update(angle_train500=original_angle(X[:500], A, t), angle_heldout=original_angle(held_out, A, t), **profile(A))
        rows.append(row)

    for weight in (100.0, 500.0, 1000.0, PUBLISHED_WEIGHT, 5e4, 5e5):
        A, t, prior = lagxai_operator(X, Y, 1.0, weight, 5)
        describe("grid", A, t, lam_ortho=weight, dist_to_prior=float(np.linalg.norm(A - prior) / np.linalg.norm(prior)))

    mu_x, mu_y = X.mean(0), Y.mean(0)
    for name, A in (("identity", np.eye(X.shape[1])), ("prior_only", prior)):
        describe(name, A, mu_y - mu_x @ A.T)

    for rep in range(20):
        b = rng.integers(0, len(pos), len(pos))
        A, t, _ = lagxai_operator(X[b], Y[b], 1.0, PUBLISHED_WEIGHT, 5)
        describe("bootstrap", A, t, rep=rep, lam_ortho=PUBLISHED_WEIGHT)

    Xc, Yc = X - mu_x, Y - mu_y
    c = float((Xc * Yc).sum() / (Xc * Xc).sum())
    eps = Yc - c * Xc
    for rep in range(10):
        Ys = mu_y + c * Xc + eps[rng.permutation(len(pos))]
        A, t, _ = lagxai_operator(X, Ys, 1.0, PUBLISHED_WEIGHT, 5)
        describe("no_rotation", A, t, with_auc=False, rep=rep, lam_ortho=PUBLISHED_WEIGHT, shrink=c)

    pd.DataFrame(rows).to_csv(os.path.join(cm.RES, "lagxai_replication.csv"), index=False)


if __name__ == "__main__":
    main()
