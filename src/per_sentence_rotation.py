"""Rotation of every held-out sentence by the fitted orthogonal factor.

For every held-out source vector u the colatitude is the angle between u and R u, and the azimuth is the
direction of the tangential displacement projected on two fixed orthonormal directions. Three kinds of pairs
are used: paraphrase pairs, reference pairs without rotation, and reference pairs into which a rotation of
30 degrees is planted (one orthogonal matrix for all vectors, acting in d / 2 fixed planes).
Encoder: all-MiniLM-L6-v2; corpus: QQP. Output: results/per_sentence_rotation.npz
"""
import os

import numpy as np

import common as cm

PLANTED_DEGREES = 30.0


def planted_rotation(d, degrees, rng):
    """Orthogonal matrix that rotates by the given angle in d // 2 mutually orthogonal planes of a random basis."""
    basis = np.linalg.qr(rng.standard_normal((d, d)))[0]
    G = np.eye(d)
    a = np.radians(degrees)
    for k in range(d // 2):
        G[2 * k:2 * k + 2, 2 * k:2 * k + 2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return basis @ G @ basis.T


def main():
    rng = np.random.default_rng(cm.SEED)
    D = cm.load("minilm", "qqp")
    X1, X2, y = D["train"]
    T1, _, ty = D["test"]
    live = cm.live_columns(X1)
    X, Y, T = X1[y == 1][:, live], X2[y == 1][:, live], T1[ty == 1][:, live]
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    c = float((Xc * Yc).sum() / (Xc * Xc).sum())
    eps = Yc - c * Xc
    reference = Y.mean(0) + c * Xc + eps[rng.permutation(len(X))]
    frame = np.linalg.qr(rng.standard_normal((X.shape[1], 2)))[0]
    Q = planted_rotation(X.shape[1], PLANTED_DEGREES, rng)
    planted = Y.mean(0) + c * (Xc @ Q.T) + eps[rng.permutation(len(X))]

    sizes = (250, 1000, len(X))
    out = {"sizes": np.array(sizes)}
    for n in sizes:
        idx = rng.choice(len(X), n, replace=False)
        for tag, target in (("observed", Y), ("reference", reference), ("planted", planted)):
            mx = X[idx].mean(0)
            R, _ = cm.procrustes(X[idx] - mx, target[idx] - target[idx].mean(0))
            U = T - mx
            U /= np.linalg.norm(U, axis=1, keepdims=True)
            V = U @ R.T
            cosine = np.clip((U * V).sum(1), -1, 1)
            tangent = V - cosine[:, None] * U
            out[f"colatitude_{tag}_{n}"] = np.degrees(np.arccos(cosine))
            out[f"azimuth_{tag}_{n}"] = np.arctan2(tangent @ frame[:, 1], tangent @ frame[:, 0])
    np.savez(os.path.join(cm.RES, "per_sentence_rotation.npz"), **out)


if __name__ == "__main__":
    main()
