"""Decision rule for the descriptors of the orthogonal factor (action angle, sign of the determinant).

Given training pairs (X, Y), held-out pairs (T, TY) and groups of pairs that share a source sentence:
  Check 1, well-definedness. The descriptor is unchanged under random row orders: the angle stays within
           0.01 degrees and the sign is the same; for the sign the ratio of the extreme singular values of
           the cross-covariance must also exceed d times the machine epsilon.
  Check 2, stability. Group bootstrap: coefficient of variation of the angle at most 0.10; the less
           frequent sign in at most 5 % of the resamples.
  Check 3, difference from the references. The isotropic and the direction-dependent reference are
           simulated at the same number of pairs: the angle must exceed the 97.5th percentile of both; the
           sign must differ from the sign that both take in at least 95 % of the simulations.
  Check 4, reproducibility and predictive gain. Split-half statistic rho on halves without common source
           sentences: the smallest value must exceed the largest reference value; the held-out R2 of the
           orthogonal map with scale must exceed that of the shrinkage map (95 % paired bootstrap of groups
           of test pairs).
Also reported: the gain of the affine map regularised towards cI over the shrinkage map, and the population
angle of the Procrustes solution of the direction-dependent reference.

Real data: sixteen combinations of encoder and corpus, and checks 1-2 after the removal of constant
coordinates for the two encoders that have them. Synthetic data: scenarios with a known answer.
Output: results/decision/<name>.json, results/decision.csv
"""
import json
import os

import numpy as np
import pandas as pd

import common as cm

OUT = os.path.join(cm.RES, "decision")
ROW_ORDERS = 4
ANGLE_TOLERANCE = 0.01
MAX_CV = 0.10
MAX_MINORITY = 0.05
R2_RESAMPLES = 500
SCENARIOS = ("isotropic", "rotation_30", "anisotropic", "rank_deficient", "reflection", "grouped",
             "rotation_5", "rotation_10", "rotation_15", "rotation_20")

UNDEFINED = "undefined"
SAMPLE_DEPENDENT = "sample-dependent"
NOT_DISTINGUISHED = "not distinguished from the references"
UNCONFIRMED = "unconfirmed structure"
ADMISSIBLE = "admissible"


def settings(d):
    """Bootstrap resamples, simulations of each reference and split-half divisions (fewer for 768 dimensions)."""
    return (200, 50, 10) if d < 400 else (100, 40, 5)


def fit(X, Y):
    """Orthogonal factor, means, ratio of the extreme singular values, optimal scale."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc)
    return U @ Vt, mx, my, float(S[-1] / S[0]), float(S.sum() / (Xc ** 2).sum())


def det_sign(R):
    return int(np.linalg.slogdet(R)[0])


def split_half(R1, R2, Tc):
    """Mean cosine between the displacements that two factors produce on held-out vectors."""
    D1, D2 = Tc @ R1.T - Tc, Tc @ R2.T - Tc
    return float(((D1 * D2).sum(1) / (np.linalg.norm(D1, axis=1) * np.linalg.norm(D2, axis=1) + 1e-12)).mean())


def squared_error(prediction, target):
    return ((target - prediction) ** 2).sum(1)


def gain_interval(base_error, error, TY, test_groups, stream):
    """Paired bootstrap interval of the difference in held-out R2; whole groups of test pairs are resampled.

    The interval has its own random stream, so it does not depend on the simulations that precede it."""
    rng = np.random.default_rng([cm.SEED, stream])
    members = cm.group_members(test_groups)
    diffs = []
    for _ in range(R2_RESAMPLES):
        i = cm.group_resample(members, rng)
        diffs.append((base_error[i].sum() - error[i].sum()) / ((TY[i] - TY[i].mean(0)) ** 2).sum())
    return [float(v) for v in np.percentile(diffs, [2.5, 97.5])]


def verdict(defined, stable, differs, reproducible):
    if not defined:
        return UNDEFINED
    if not stable:
        return SAMPLE_DEPENDENT
    if not differs:
        return NOT_DISTINGUISHED
    if not reproducible:
        return UNCONFIRMED
    return ADMISSIBLE


def audit(X, Y, T, TY, groups, test_groups, rng, tag, full=True):
    n, d = X.shape
    n_boot, n_ref, n_split = settings(d)
    res = dict(tag=tag, n=n, d=d, n_groups=int(len(np.unique(groups))), B=n_boot, N_REF=n_ref, N_SPLIT=n_split)
    R, mx, my, cond, scale = fit(X, Y)
    Tc = T - mx
    Xc, Yc = X - mx, Y - my
    c = float((Xc * Yc).sum() / (Xc * Xc).sum())
    phi, sg = cm.action_angle(R, Tc), det_sign(R)
    res.update(cond=cond, shrink=c, angle=phi, sign=sg)

    # check 1: row orders and numerical rank
    angles, signs = [], []
    for _ in range(ROW_ORDERS):
        p = rng.permutation(n)
        Rp = fit(X[p], Y[p])[0]
        angles.append(cm.action_angle(Rp, Tc))
        signs.append(det_sign(Rp))
    full_rank = cond > d * np.finfo(float).eps
    res.update(perm_sign_neg=float(np.mean(np.array(signs) < 0)), perm_angle_spread=float(max(angles) - min(angles)),
               c1_angle=bool(max(abs(a - phi) for a in angles) < ANGLE_TOLERANCE),
               c1_sign=bool(full_rank and all(s == sg for s in signs)))

    # check 2: group bootstrap
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(unique))]
    angles, signs = [], []
    for _ in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(unique), len(unique))])
        Rb, mb = fit(X[idx], Y[idx])[:2]
        angles.append(cm.action_angle(Rb, T - mb))
        signs.append(det_sign(Rb))
    angles, signs = np.array(angles), np.array(signs)
    negative = float((signs < 0).mean())
    res.update(boot_angle_mean=float(angles.mean()), boot_angle_sd=float(angles.std(ddof=1)), boot_sign_neg=negative,
               c2_angle=bool(angles.std(ddof=1) / angles.mean() <= MAX_CV),
               c2_sign=bool(min(negative, 1 - negative) <= MAX_MINORITY))
    if not full:
        return res

    # references: isotropic shrinkage c, and the direction-dependent operator S = (H^2)^(1/2),
    # where H is the symmetric part of the ridge operator
    eps_iso = Yc - c * Xc
    cut = int(0.8 * n)
    p = rng.permutation(n)
    tr, va = p[:cut], p[cut:]
    A, B = Xc[tr] - Xc[tr].mean(0), Yc[tr] - Yc[tr].mean(0)
    best, alpha = None, None
    for a in cm.ALPHAS:
        W = cm.ridge(A, B, a)
        err = ((Yc[va] - Yc[tr].mean(0) - (Xc[va] - Xc[tr].mean(0)) @ W.T) ** 2).sum()
        if best is None or err < best:
            best, alpha = err, a
    W = cm.ridge(Xc, Yc, alpha)
    w, V = np.linalg.eigh((W + W.T) / 2)
    S = (V * np.abs(w)) @ V.T
    eps_dir = Yc - Xc @ S.T
    cov = Xc.T @ Xc
    U, _, Vt = np.linalg.svd(S @ cov)
    res.update(alpha_ridge=alpha, aniso_population_angle=cm.action_angle(U @ Vt, Tc),
               commutator=float(np.linalg.norm(S @ cov - cov @ S) / np.linalg.norm(S @ cov)))

    def simulate(kind):
        if kind == "iso":
            return my + c * Xc + eps_iso[rng.permutation(n)]
        return my + Xc @ S.T + eps_dir[rng.permutation(n)]

    # check 3: difference from the references
    for kind in ("iso", "aniso"):
        angles, signs = [], []
        for _ in range(n_ref):
            Rr, mr = fit(X, simulate(kind))[:2]
            angles.append(cm.action_angle(Rr, T - mr))
            signs.append(det_sign(Rr))
        res.update({f"ref_{kind}_angle_mean": float(np.mean(angles)),
                    f"ref_{kind}_angle_q975": float(np.percentile(angles, 97.5)),
                    f"ref_{kind}_sign_neg": float(np.mean(np.array(signs) < 0))})
    bound = max(res["ref_iso_angle_q975"], res["ref_aniso_angle_q975"])
    ref_positive = all(res[f"ref_{k}_sign_neg"] <= MAX_MINORITY for k in ("iso", "aniso"))
    ref_negative = all(res[f"ref_{k}_sign_neg"] >= 1 - MAX_MINORITY for k in ("iso", "aniso"))
    res.update(envelope=bound, c3_angle=bool(phi > bound),
               c3_sign=bool((ref_positive and sg < 0) or (ref_negative and sg > 0)))

    # check 4: split-half reproducibility and predictive gain
    observed, reference = [], {"iso": [], "aniso": []}
    for _ in range(n_split):
        half = rng.permutation(len(unique)) % 2
        a, b = half[inverse] == 0, half[inverse] == 1
        observed.append(split_half(fit(X[a], Y[a])[0], fit(X[b], Y[b])[0], Tc))
        for kind in ("iso", "aniso"):
            Ys = simulate(kind)
            reference[kind].append(split_half(fit(X[a], Ys[a])[0], fit(X[b], Ys[b])[0], Tc))
    reference_max = max(max(reference["iso"]), max(reference["aniso"]))
    TYc = TY - my
    total = ((TY - TY.mean(0)) ** 2).sum()
    err_shrink = squared_error(c * Tc, TYc)
    err_orth = squared_error(scale * (Tc @ R.T), TYc)
    lo, hi = gain_interval(err_shrink, err_orth, TY, test_groups, 1)
    res.update(rho_mean=float(np.mean(observed)), rho_min=float(min(observed)),
               rho_ref_iso=float(np.mean(reference["iso"])), rho_ref_aniso=float(np.mean(reference["aniso"])),
               rho_ref_max=float(reference_max),
               dr2_orth_vs_shrink=float((err_shrink.sum() - err_orth.sum()) / total), dr2_lo=lo, dr2_hi=hi,
               c4=bool(min(observed) > reference_max and lo > 0))

    # affine map regularised towards cI against the shrinkage map
    mtr, ytr = Xc[tr].mean(0), Yc[tr].mean(0)
    c_inner = float(((Xc[tr] - mtr) * (Yc[tr] - ytr)).sum() / ((Xc[tr] - mtr) ** 2).sum())
    best, alpha6 = None, None
    for a in cm.ALPHAS:
        W6 = cm.ridge(Xc[tr] - mtr, Yc[tr] - ytr, a, target=c_inner)
        err = ((Yc[va] - ytr - (Xc[va] - mtr) @ W6.T) ** 2).sum()
        if best is None or err < best:
            best, alpha6 = err, a
    err_m6 = squared_error(Tc @ cm.ridge(Xc, Yc, alpha6, target=c).T, TYc)
    lo6, hi6 = gain_interval(err_shrink, err_m6, TY, test_groups, 2)
    res.update(r2_shrink=float(1 - err_shrink.sum() / total), r2_m6=float(1 - err_m6.sum() / total), alpha_m6=alpha6,
               dr2_m6=float((err_shrink.sum() - err_m6.sum()) / total), dr2_m6_lo=lo6, dr2_m6_hi=hi6)

    res["verdict_angle"] = verdict(res["c1_angle"], res["c2_angle"], res["c3_angle"], res["c4"])
    res["verdict_sign"] = verdict(res["c1_sign"], res["c2_sign"], res["c3_sign"], res["c4"])
    return res


def real(model, corpus, live_only=False):
    D = cm.load(model, corpus)
    X1, X2, y = D["train"]
    T1, T2, ty = D["test"]
    P, Q = y == 1, ty == 1
    cols = cm.live_columns(X1) if live_only else np.ones(X1.shape[1], bool)
    groups = pd.factorize(cm.pairs(corpus, "train").s1[P])[0]
    test_groups = pd.factorize(cm.pairs(corpus, "test").s1[Q])[0]
    rng = np.random.default_rng(cm.SEED)
    tag = f"{model}__{corpus}" + ("__live" if live_only else "")
    return audit(X1[P][:, cols], X2[P][:, cols], T1[Q][:, cols], T2[Q][:, cols], groups, test_groups, rng, tag,
                 full=not live_only)


def synthetic(name):
    """Pairs built on the QQP sources of all-MiniLM-L6-v2 with the residuals of the real pairs."""
    rng = np.random.default_rng(cm.SEED + 7)
    D = cm.load("minilm", "qqp")
    X1, X2, y = D["train"]
    T1, T2, ty = D["test"]
    live = cm.live_columns(X1)
    X, Y, T, TY = X1[y == 1][:, live], X2[y == 1][:, live], T1[ty == 1][:, live], T2[ty == 1][:, live]
    mx, my = X.mean(0), Y.mean(0)
    Xc, Tc = X - mx, T - mx
    c = float((Xc * (Y - my)).sum() / (Xc * Xc).sum())
    eps, eps_test = (Y - my) - c * Xc, (TY - my) - c * Tc
    d = X.shape[1]
    groups = np.arange(len(X))
    A = c * np.eye(d)
    if name.startswith("rotation"):
        # one orthogonal matrix for all vectors: the given angle in d // 2 fixed planes of a random basis
        basis = np.linalg.qr(rng.standard_normal((d, d)))[0]
        G = np.eye(d)
        a = np.radians(float(name.split("_")[1]))
        for k in range(d // 2):
            G[2 * k:2 * k + 2, 2 * k:2 * k + 2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        A = c * (basis @ G @ basis.T)
    elif name == "anisotropic":
        # symmetric positive definite operator that does not commute with the covariance of the sources
        basis = np.linalg.qr(rng.standard_normal((d, d)))[0]
        A = (basis * rng.uniform(0.35, 1.0, d)) @ basis.T
    elif name == "reflection":
        # Householder reflection of the first principal direction of the sources
        v = np.linalg.svd(Xc, full_matrices=False)[2][0]
        A = c * (np.eye(d) - 2 * np.outer(v, v))
    Ys = my + Xc @ A.T + eps[rng.permutation(len(X))]
    TYs = my + Tc @ A.T + eps_test[rng.permutation(len(T))]
    Xs, Ts = X, T
    if name == "rank_deficient":
        pad = lambda M: np.hstack([M, np.zeros((len(M), 2))])
        Xs, Ys, Ts, TYs = pad(X), pad(Ys), pad(T), pad(TYs)
    if name == "grouped":
        # 850 sources, each used five times with different residuals
        repeated = np.repeat(rng.choice(len(X), 850, replace=False), 5)
        Xs = X[repeated]
        Ys = my + (Xs - mx) @ A.T + eps[rng.permutation(len(X))[:len(repeated)]]
        groups = np.repeat(np.arange(850), 5)
    test_groups = pd.factorize(cm.pairs("qqp", "test").s1[ty == 1])[0]
    return audit(Xs, Ys, Ts, TYs, groups, test_groups, rng, "syn__" + name)


def cached(tag, compute):
    path = os.path.join(OUT, tag + ".json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    result = compute()
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    os.replace(path + ".tmp", path)
    print(tag, result.get("verdict_angle", "checks 1-2"), "|", result.get("verdict_sign", ""), flush=True)
    return result


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = [cached("syn__" + name, lambda name=name: synthetic(name)) for name in SCENARIOS]
    for model in cm.MODELS:
        for corpus in cm.CORPORA:
            rows.append(cached(f"{model}__{corpus}", lambda: real(model, corpus)))
            if not cm.live_columns(cm.load(model, corpus)["train"][0]).all():
                rows.append(cached(f"{model}__{corpus}__live", lambda: real(model, corpus, live_only=True)))
    pd.DataFrame(rows).to_csv(os.path.join(cm.RES, "decision.csv"), index=False)


if __name__ == "__main__":
    main()
