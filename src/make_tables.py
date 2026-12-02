"""Numerical tables of the paper from the files in results/. Output: results/tables/*.csv

  corpora.csv      sizes of the corpora and the mean cosine similarity of paraphrase pairs
  family.csv       held-out R2 of the nested family on paraphrase pairs
  angle.csv        action angle, its references and prediction, split-half reproducibility
  sign.csv         checks of the sign of the determinant
  replication.csv  replication of the LAG-XAI estimator
  auc.csv          AUC of cosine similarity and differences of other scores to it
  synthetic.csv    decision rule on synthetic pairs with a known answer
  verdicts.csv     verdicts for the paraphrase pairs and the gain of the map regularised towards cI
"""
import glob
import json
import os

import pandas as pd

import common as cm

OUT = os.path.join(cm.RES, "tables")
ENCODER = {key: name.split("/")[-1] for key, (name, _) in cm.ENCODERS.items()}
CORPUS = {"mrpc": "MRPC", "pit": "PIT-2015", "paws": "PAWS", "qqp": "QQP"}
SCENARIOS = [("isotropic", "Isotropic shrinkage with noise"),
             ("anisotropic", "Anisotropic symmetric deformation"),
             ("grouped", "Isotropic shrinkage, five pairs per source"),
             ("rank_deficient", "Isotropic shrinkage, two constant coordinates"),
             ("rotation_5", "Planted rotation of 5 degrees"),
             ("rotation_10", "Planted rotation of 10 degrees"),
             ("rotation_15", "Planted rotation of 15 degrees"),
             ("rotation_20", "Planted rotation of 20 degrees"),
             ("rotation_30", "Planted rotation of 30 degrees"),
             ("reflection", "Planted reflection of one direction")]


def result(name):
    return pd.read_csv(os.path.join(cm.RES, name))


def combinations():
    return [(corpus, model) for corpus in cm.CORPORA for model in cm.MODELS]


def interval(value, low, high):
    return f"{value:+.3f} [{low:+.3f}; {high:+.3f}]"


def corpora():
    fit = result("fit.csv")
    rows = []
    for corpus in cm.CORPORA:
        train, test = cm.pairs(corpus, "train"), cm.pairs(corpus, "test")
        cosine = fit[(fit.corpus == corpus) & (fit.condition == "para") & (fit.model == "minilm")].mean_cos.iloc[0]
        rows.append({"corpus": CORPUS[corpus], "training_pairs": len(train), "training_paraphrases": int(train.label.sum()),
                     "distinct_sources": train.s1[train.label == 1].nunique(), "test_pairs": len(test),
                     "test_paraphrases": int(test.label.sum()), "mean_cosine_minilm": round(cosine, 2)})
    return pd.DataFrame(rows)


def family():
    fit = result("fit.csv")
    fit = fit[fit.condition == "para"]
    rows = []
    for corpus, model in combinations():
        r = fit[(fit.model == model) & (fit.corpus == corpus)].iloc[0]
        rows.append({"corpus": CORPUS[corpus], "encoder": ENCODER[model], "n": int(r.n_train),
                     "M0_identity": r.identity, "M1_shrinkage": r.shrink, "M2_orthogonal": r.orth,
                     "M3_orthogonal_scale": r.orth_scale, "M4_affine": r.affine, "M5_affine_to_identity": r.affine_id})
    return pd.DataFrame(rows).round(3)


def angle(dec):
    theory = result("theory_check.csv")
    rows = []
    for corpus, model in combinations():
        t = theory[(theory.model == model) & (theory.corpus == corpus)].sort_values("n").iloc[-1]
        r = dec[f"{model}__{corpus}"]
        rows.append({"corpus": CORPUS[corpus], "encoder": ENCODER[model], "n": int(t.n), "observed": r["angle"],
                     "isotropic_reference": r["ref_iso_angle_mean"], "prediction": t.pred_first_order,
                     "directional_reference": r["ref_aniso_angle_mean"], "directional_population": r["aniso_population_angle"],
                     "rho_observed": r["rho_mean"], "rho_isotropic": r["rho_ref_iso"], "rho_directional": r["rho_ref_aniso"]})
    return pd.DataFrame(rows).round(2)


def sign(dec):
    constant = result("constant_coordinates.csv").set_index("model").n_constant
    rows = []
    for corpus, model in combinations():
        r = dec[f"{model}__{corpus}"]
        live = dec.get(f"{model}__{corpus}__live", {})
        rows.append({"corpus": CORPUS[corpus], "encoder": ENCODER[model], "constant_coordinates": int(constant[model]),
                     "singular_value_ratio": f"{r['cond']:.1e}", "negative_row_orders": r["perm_sign_neg"],
                     "negative_bootstrap": r["boot_sign_neg"], "negative_row_orders_live": live.get("perm_sign_neg"),
                     "negative_bootstrap_live": live.get("boot_sign_neg")})
    return pd.DataFrame(rows)


def replication():
    r = result("lagxai_replication.csv")
    columns = ["angle_train500", "angle_heldout", "deformation", "det", "trace_angle", "auc"]
    rows = []
    for _, g in r[r.part == "grid"].iterrows():
        rows.append({"variant": f"lambda_ortho = {g.lam_ortho:g}", **{c: g[c] for c in columns}})
    for part, name in (("prior_only", "orthogonal factor alone"), ("identity", "identity with translation")):
        g = r[r.part == part].iloc[0]
        rows.append({"variant": name, **{c: g[c] for c in columns}})
    table = pd.DataFrame(rows)
    table["det"] = table["det"].abs()
    for part, name in (("bootstrap", "bootstrap of training pairs"), ("no_rotation", "reference pairs without rotation")):
        g = r[r.part == part]
        for stat in ("min", "max"):
            row = {"variant": f"{name}, {stat}"}
            for c in columns:
                values = g[c].abs() if c == "det" else g[c]
                row[c] = getattr(values, stat)()
            table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    return table.round(6)


def auc():
    d = result("detector.csv")
    rows = []
    for corpus, model in combinations():
        sub = d[(d.model == model) & (d.corpus == corpus)].set_index("score")
        row = {"corpus": CORPUS[corpus], "encoder": ENCODER[model], "cosine": round(sub.loc["cosine", "auc"], 3)}
        for score, name in (("resid_affine", "residual_M4"), ("resid_affine_id", "residual_M5"),
                            ("mahalanobis_diff", "mahalanobis"), ("supervised_logreg", "supervised")):
            s = sub.loc[score]
            row[name] = interval(s.diff_vs_cosine, s.diff_lo, s.diff_hi)
        rows.append(row)
    return pd.DataFrame(rows)


def complementarity():
    c = result("complementarity.csv")
    rows = []
    for corpus, model in combinations():
        sub = c[(c.model == model) & (c.corpus == corpus)].set_index("operator")
        row = {"corpus": CORPUS[corpus], "encoder": ENCODER[model], "cosine": round(sub.loc["affine", "auc_cosine"], 3)}
        for operator, name in (("affine", "gain_with_residual_M4"), ("affine_id", "gain_with_residual_M5")):
            s = sub.loc[operator]
            row[name] = interval(s["diff"], s.diff_lo, s.diff_hi)
        rows.append(row)
    return pd.DataFrame(rows)


def synthetic(dec):
    rows = []
    for key, name in SCENARIOS:
        r = dec["syn__" + key]
        rows.append({"scenario": name, "angle": round(r["angle"], 2), "upper_bound_of_references": round(r["envelope"], 2),
                     "rho_min": round(r["rho_min"], 2), "rho_reference_max": round(r["rho_ref_max"], 2),
                     "gain_M3_over_M1": interval(r["dr2_orth_vs_shrink"], r["dr2_lo"], r["dr2_hi"]),
                     "verdict_angle": r["verdict_angle"], "negative_bootstrap": r["boot_sign_neg"],
                     "negative_directional_reference": r["ref_aniso_sign_neg"], "verdict_sign": r["verdict_sign"]})
    return pd.DataFrame(rows)


def verdicts(dec):
    rows = []
    for corpus, model in combinations():
        r = dec[f"{model}__{corpus}"]
        rows.append({"corpus": CORPUS[corpus], "encoder": ENCODER[model],
                     "cv_of_angle": round(r["boot_angle_sd"] / r["boot_angle_mean"], 3),
                     "upper_bound_of_references": round(r["envelope"], 2),
                     "rho_min": round(r["rho_min"], 2), "rho_reference_max": round(r["rho_ref_max"], 2),
                     "gain_M3_over_M1": round(r["dr2_orth_vs_shrink"], 3),
                     "verdict_angle": r["verdict_angle"], "verdict_sign": r["verdict_sign"],
                     "gain_M6_over_M1": interval(r["dr2_m6"], r["dr2_m6_lo"], r["dr2_m6_hi"])})
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    dec = {}
    for path in glob.glob(os.path.join(cm.RES, "decision", "*.json")):
        with open(path, encoding="utf-8") as f:
            dec[os.path.basename(path)[:-5]] = json.load(f)
    tables = {"corpora": corpora(), "family": family(), "angle": angle(dec), "sign": sign(dec), "replication": replication(),
              "auc": auc(), "complementarity": complementarity(), "synthetic": synthetic(dec),
              "verdicts": verdicts(dec)}
    for name, table in tables.items():
        table.to_csv(os.path.join(OUT, name + ".csv"), index=False)
        print(name, table.shape)


if __name__ == "__main__":
    main()
