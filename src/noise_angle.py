"""First-order prediction of the angle that estimation noise produces under the reference model
y = mu_y + c (x - mu_x) + eps, compared with the simulated reference and with the observed angle.

In the eigenbasis of the covariance of the sources (eigenvalues l_i, residual variances e_i):
    Omega_ij = (N_ij - N_ji) / (c (l_i + l_j)),   Var N_ij = e_i l_j / n,
    phi^2 = (1 / n) sum_{i != j} l_j (e_i l_j + e_j l_i) / (c^2 (l_i + l_j)^2) / sum_j l_j.
Directions with a relative eigenvalue below 1e-9 are excluded.
Requires results/stability.csv (nested_family.py). Output: results/theory_check.csv
"""
import os

import numpy as np
import pandas as pd

import common as cm


def main():
    stability = pd.read_csv(os.path.join(cm.RES, "stability.csv"))
    rows = []
    for model in cm.MODELS:
        for corpus in cm.CORPORA:
            X1, X2, y = cm.load(model, corpus)["train"]
            X, Y = X1[y == 1], X2[y == 1]
            Xc, Yc = X - X.mean(0), Y - Y.mean(0)
            c = float((Xc * Yc).sum() / (Xc * Xc).sum())
            eps = Yc - c * Xc
            lam, V = np.linalg.eigh(Xc.T @ Xc / len(X))
            keep = lam > 1e-9 * lam.max()
            lam, V = lam[keep], V[:, keep]
            e = ((eps @ V) ** 2).mean(0)
            pair_sum = lam[:, None] + lam[None, :]
            term = (e[:, None] * lam[None, :] + e[None, :] * lam[:, None]) / (c ** 2 * pair_sum ** 2)
            np.fill_diagonal(term, 0.0)
            k = float((term * lam[None, :]).sum() / lam.sum())            # phi^2 = k / n
            k_iso = (len(lam) - 1) * e.mean() / (2 * c ** 2 * lam.mean())  # isotropic closed form
            sub = stability[(stability.model == model) & (stability.corpus == corpus)]
            for n in sorted(sub.n.unique()):
                at_n = sub[sub.n == n]
                rows.append(dict(model=model, corpus=corpus, n=int(n), rank=int(keep.sum()), shrink=c,
                                 pred_first_order=float(np.degrees(np.sqrt(k / n))),
                                 pred_isotropic=float(np.degrees(np.sqrt(k_iso / n))),
                                 reference=at_n[at_n.kind == "reference"].action_angle.mean(),
                                 observed=at_n[at_n.kind.isin(["size", "observed_full"])].action_angle.mean()))
    pd.DataFrame(rows).to_csv(os.path.join(cm.RES, "theory_check.csv"), index=False)


if __name__ == "__main__":
    main()
