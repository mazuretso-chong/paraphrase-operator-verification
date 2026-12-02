"""Numerically constant coordinates of the embeddings.

For every encoder the standard deviation and the largest absolute value of each coordinate are computed over all
sentences of the four corpora. A coordinate is called constant when its standard deviation is below 1e-6.
Output: results/constant_coordinates.csv, results/coordinate_std.npz
"""
import os

import numpy as np
import pandas as pd

import common as cm


def main():
    rows, std = [], {}
    for model in cm.MODELS:
        E = np.vstack([np.load(os.path.join(cm.EMB, f"{model}__{corpus}.npy")) for corpus in cm.CORPORA])
        std[model] = E.std(0)
        constant = np.flatnonzero(std[model] < 1e-6)
        rows.append(dict(model=model, dim=E.shape[1], sentences=len(E), n_constant=len(constant),
                         constant=" ".join(map(str, constant)),
                         max_abs=float(np.abs(E[:, constant]).max()) if len(constant) else np.nan))
    pd.DataFrame(rows).to_csv(os.path.join(cm.RES, "constant_coordinates.csv"), index=False)
    np.savez(os.path.join(cm.RES, "coordinate_std.npz"), **std)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
