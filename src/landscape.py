"""Action angle of the orthogonal factor over a grid of the number of pairs and the dimension.

The dimension is varied by a random orthonormal projection of the embeddings (constant coordinates removed).
At every node the angle is computed for the paraphrase pairs and for reference pairs without rotation.
Encoder: all-MiniLM-L6-v2; corpora: QQP and PIT-2015. Output: results/landscape.npz
"""
import os

import numpy as np

import common as cm

PAIRS = [250, 500, 1000, 2000, 4000]
DIMS = [24, 48, 96, 192, 381]
REPEATS = 3


def fitted_angle(X, Y, held_out):
    mx = X.mean(0)
    R, _ = cm.procrustes(X - mx, Y - Y.mean(0))
    return cm.action_angle(R, held_out - mx)


def main():
    out = {"pairs": np.array(PAIRS), "dims": np.array(DIMS)}
    for corpus in ("qqp", "pit"):
        rng = np.random.default_rng(cm.SEED)
        D = cm.load("minilm", corpus)
        X1, X2, y = D["train"]
        T1, _, ty = D["test"]
        live = cm.live_columns(X1)
        X, Y, T = X1[y == 1][:, live], X2[y == 1][:, live], T1[ty == 1][:, live]
        observed = np.full((len(DIMS), len(PAIRS)), np.nan)
        reference = observed.copy()
        for i, d in enumerate(DIMS):
            Q = np.linalg.qr(rng.standard_normal((X.shape[1], d)))[0] if d < X.shape[1] else np.eye(X.shape[1])
            Xd, Yd, Td = X @ Q, Y @ Q, T @ Q
            Xc, Yc = Xd - Xd.mean(0), Yd - Yd.mean(0)
            c = float((Xc * Yc).sum() / (Xc * Xc).sum())
            eps = Yc - c * Xc
            for j, n in enumerate(PAIRS):
                size = min(n, len(Xd))
                obs, ref = [], []
                for _ in range(REPEATS):
                    idx = rng.choice(len(Xd), size, replace=False)
                    Ys = Yd.mean(0) + c * Xc + eps[rng.permutation(len(Xd))]
                    obs.append(fitted_angle(Xd[idx], Yd[idx], Td))
                    ref.append(fitted_angle(Xd[idx], Ys[idx], Td))
                observed[i, j], reference[i, j] = np.mean(obs), np.mean(ref)
        out[f"observed_{corpus}"], out[f"reference_{corpus}"] = observed, reference
    np.savez(os.path.join(cm.RES, "landscape.npz"), **out)


if __name__ == "__main__":
    main()
