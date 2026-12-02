"""Figures 2-9 of the paper from the files in results/. Figure 1 is a diagram drawn in the manuscript.

Usage: python make_figures.py [family angle rotation landscape coordinates replication auc outcome]
The fonts are those of the manuscript; where one is not installed, matplotlib substitutes its default.
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

import common as cm

WIDTH = 6.3  # inches; the text width of the manuscript is 16.5 cm
MODEL_NAME = {"minilm": "MiniLM-L6", "bge": "BGE-small", "e5": "mE5-small", "mpnet": "MPNet-base"}
CORPUS_NAME = {"mrpc": "MRPC", "pit": "PIT-2015", "paws": "PAWS", "qqp": "QQP"}


def style(**params):
    plt.rcdefaults()
    plt.rcParams.update(params)


def save(fig, name):
    os.makedirs(cm.FIG, exist_ok=True)
    fig.savefig(os.path.join(cm.FIG, name + ".png"), dpi=300)
    plt.close(fig)


def result(name):
    return pd.read_csv(os.path.join(cm.RES, name))


def decisions():
    return {os.path.basename(p)[:-5]: json.load(open(p, encoding="utf-8"))
            for p in glob.glob(os.path.join(cm.RES, "decision", "*.json"))}


def fig_family():
    """Fig. 2. Held-out R2 along the nested family."""
    style(**{"font.family": "Arial", "font.size": 8})
    fit = result("fit.csv")
    fit = fit[fit.condition == "para"]
    columns = ["identity", "shrink", "orth", "orth_scale", "affine", "affine_id"]
    labels = ["I", "cI", "R", "sR", "W", "W*"]
    colour = {"minilm": "#1b7837", "bge": "#c51b7d", "e5": "#2166ac", "mpnet": "#e08214"}
    marker = {"minilm": "o", "bge": "s", "e5": "^", "mpnet": "D"}
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.35))
    for ax, corpus in zip(axes, cm.CORPORA):
        for model in cm.MODELS:
            row = fit[(fit.model == model) & (fit.corpus == corpus)].iloc[0]
            ax.plot(range(6), [row[k] for k in columns], marker=marker[model], ms=3.5, lw=1.0,
                    color=colour[model], label=MODEL_NAME[model])
        ax.axvline(1, color="0.8", lw=4, zorder=0)
        ax.set_xticks(range(6))
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_title(CORPUS_NAME[corpus], fontsize=8.5, pad=3)
        ax.grid(axis="y", lw=0.3, color="0.85")
        ax.tick_params(length=2, pad=2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Held-out $R^2$")
    axes[1].axhline(0, color="k", lw=0.5)
    axes[2].set_ylim(0.920, 0.946)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False, fontsize=8, handlelength=1.6, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=0.6)
    save(fig, "fig2_family")


def fig_angle():
    """Fig. 3. Action angle against the number of training pairs, all-MiniLM-L6-v2."""
    style(**{"font.family": "Times New Roman", "font.size": 9, "mathtext.fontset": "stix"})
    theory = result("theory_check.csv")
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.2), sharey=True)
    for ax, corpus in zip(axes, cm.CORPORA):
        t = theory[(theory.model == "minilm") & (theory.corpus == corpus)].sort_values("n")
        ax.loglog(t.n, t.pred_first_order, "k-", lw=0.9, label="first-order prediction (10)")
        ax.loglog(t.n, t.reference, "k--", lw=0.9, marker="s", ms=3.5, mfc="white", label="simulated pairs without rotation")
        ax.loglog(t.n, t.observed, "k", lw=0, marker="o", ms=3.8, label="observed paraphrase pairs")
        ax.set_title(CORPUS_NAME[corpus], fontsize=9, pad=3)
        ax.set_xlabel("number of pairs $n$")
        ax.set_xticks([250, 1000, 4000])
        ax.set_xticklabels(["250", "1000", "4000"])
        ax.set_yticks([2, 5, 10, 20, 50])
        ax.set_yticklabels(["2", "5", "10", "20", "50"])
        ax.minorticks_off()
        ax.tick_params(direction="in", length=2.5)
        ax.set_xlim(200, 5500)
        ax.set_ylim(1.8, 85)
    axes[0].set_ylabel("action angle, degrees")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, fontsize=8.5, handlelength=2.6, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.4)
    save(fig, "fig3_angle")


def fig_rotation():
    """Fig. 4. Rotation of every held-out sentence: paraphrases, reference, planted rotation."""
    style(**{"font.family": "Calibri", "font.size": 8.5})
    data = np.load(os.path.join(cm.RES, "per_sentence_rotation.npz"))
    sizes = [int(v) for v in data["sizes"]]
    colours = ["#7b3294", "#e08214", "#1b7837"]
    panels = (("observed", "(a) paraphrase pairs"), ("reference", "(b) reference pairs, no rotation"),
              ("planted", "(c) planted rotation of 30°"))
    u = np.linspace(0, 2 * np.pi, 80)
    v = np.radians(np.linspace(0, 64, 24))
    fig = plt.figure(figsize=(WIDTH, 2.7))
    for k, (tag, title) in enumerate(panels):
        ax = fig.add_axes([-0.035 + 0.333 * k, 0.02, 0.40, 1.0], projection="3d")
        ax.patch.set_alpha(0)
        ax.set_axis_off()
        ax.view_init(elev=46, azim=-60)
        ax.set_box_aspect((1, 1, 0.5), zoom=1.12)
        ax.plot_surface(np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)), np.outer(np.ones_like(u), np.cos(v)),
                        color="#dfe6ee", alpha=0.35, linewidth=0, shade=False)
        for latitude in (15, 30, 45, 60):
            r, z = np.sin(np.radians(latitude)), np.cos(np.radians(latitude))
            ax.plot(r * np.cos(u), r * np.sin(u), np.full_like(u, z), color="#8795a6", lw=0.45,
                    ls="-" if latitude == 30 else (0, (4, 2)))
            ax.text(r * np.cos(np.radians(-78)), r * np.sin(np.radians(-78)), z + 0.012, "%d°" % latitude,
                    fontsize=6.5, color="#3c4856", ha="center", va="bottom", zorder=30)
        for meridian in np.radians(np.arange(0, 360, 45)):
            ax.plot(np.sin(v) * np.cos(meridian), np.sin(v) * np.sin(meridian), np.cos(v), color="#b9c3cf", lw=0.3)
        rng = np.random.default_rng(5)
        for n, colour in zip(sizes, colours):
            colat, azimuth = np.radians(data[f"colatitude_{tag}_{n}"]), data[f"azimuth_{tag}_{n}"]
            shown = rng.choice(len(colat), 700, replace=False)
            ax.scatter(np.sin(colat[shown]) * np.cos(azimuth[shown]), np.sin(colat[shown]) * np.sin(azimuth[shown]),
                       np.cos(colat[shown]) + 0.004, s=2.2, color=colour, alpha=0.75, linewidths=0, depthshade=False)
        ax.scatter([0], [0], [1.006], s=26, color="black", marker="*", depthshade=False, zorder=20)
        ax.set_xlim(-0.9, 0.9)
        ax.set_ylim(-0.9, 0.9)
        ax.set_zlim(0.44, 1.0)
        fig.text(0.02 + 0.333 * k, 0.94, title, fontsize=9, ha="left", va="center")
    handles = [Line2D([], [], marker="*", ls="", ms=7, color="black", label="the sentence itself (no change)")]
    handles += [Line2D([], [], marker="o", ls="", ms=4.5, color=c, label="{:,} pairs".format(n)) for n, c in zip(sizes, colours)]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.2, columnspacing=1.6, title="operator fitted on", title_fontsize=8)
    save(fig, "fig4_rotation")


def fig_landscape():
    """Fig. 5. Action angle over the number of pairs and the dimension of a random projection."""
    style(**{"font.family": "Cambria", "font.size": 8.5, "mathtext.fontset": "stix"})
    data = np.load(os.path.join(cm.RES, "landscape.npz"))
    pairs, dims = data["pairs"], data["dims"]
    gx, gy = np.meshgrid(np.log2(pairs), np.log2(dims))
    fig = plt.figure(figsize=(WIDTH, 3.15))
    for k, (corpus, title) in enumerate((("qqp", "(a) QQP"), ("pit", "(b) PIT-2015"))):
        ax = fig.add_axes([0.02 + 0.5 * k, 0.06, 0.46, 0.86], projection="3d")
        ax.set_box_aspect((1, 1, 0.78), zoom=0.93)
        reference, observed = data[f"reference_{corpus}"], data[f"observed_{corpus}"]
        ax.plot_surface(gx, gy, reference, cmap="YlGnBu", vmin=0, vmax=70, alpha=0.78, edgecolor="#35506b",
                        linewidth=0.35, rstride=1, cstride=1, shade=False)
        for i in range(len(dims)):
            for j in range(len(pairs)):
                ax.plot([gx[i, j]] * 2, [gy[i, j]] * 2, [reference[i, j], observed[i, j]], color="#b03a2e", lw=0.7)
        ax.scatter(gx.ravel(), gy.ravel(), observed.ravel(), s=13, c="#b03a2e", edgecolors="white", linewidths=0.3,
                   depthshade=False, zorder=10)
        ax.set_xticks(np.log2(pairs))
        ax.set_xticklabels([str(v) for v in pairs], fontsize=7)
        ax.set_yticks(np.log2(dims))
        ax.set_yticklabels([str(v) for v in dims], fontsize=7)
        ax.set_zlim(0, 70)
        ax.set_zticks([0, 20, 40, 60])
        ax.tick_params(axis="z", labelsize=7, pad=0)
        ax.tick_params(axis="x", pad=-3)
        ax.tick_params(axis="y", pad=-3)
        ax.set_xlabel("number of pairs $n$", fontsize=8, labelpad=-4)
        ax.set_ylabel("dimension $d$", fontsize=8, labelpad=-4)
        ax.set_zlabel("action angle, degrees", fontsize=8, labelpad=-7)
        ax.view_init(elev=22, azim=-52)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor("white")
            axis.pane.set_edgecolor("#b8c0c8")
        fig.text(0.03 + 0.5 * k, 0.94, title, fontsize=9.5, ha="left", va="center")
    handles = [Line2D([], [], marker="s", ls="", ms=7, mfc="#7fcdbb", mec="#35506b", mew=0.5,
                      label="reference pairs without rotation (surface)"),
               Line2D([], [], marker="o", ls="", ms=5, mfc="#b03a2e", mec="white", label="paraphrase pairs")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig5_landscape")


def fig_coordinates():
    """Fig. 6. Standard deviation of every coordinate; sign of det(A) of the replicated operator."""
    style(**{"font.family": "Palatino Linotype", "font.size": 8})
    std = np.load(os.path.join(cm.RES, "coordinate_std.npz"))
    replication = result("lagxai_replication.csv")
    red, ink = "#c0392b", "#34495e"
    fig = plt.figure(figsize=(WIDTH, 3.7))
    grid = fig.add_gridspec(3, 1, height_ratios=[1.3, 1.3, 0.36], hspace=0.95, left=0.085, right=0.985, top=0.94, bottom=0.03)
    panels = (("mpnet", "all-mpnet-base-v2, 768 coordinates"), ("bge", "bge-small-en-v1.5, 384 coordinates"))
    for k, (model, name) in enumerate(panels):
        ax = fig.add_subplot(grid[k])
        s = np.maximum(std[model], 3e-9)
        index = np.arange(len(s))
        constant = s < 1e-6
        ax.axhspan(1e-9, 1e-6, color="#fbeeee", lw=0)
        ax.scatter(index[~constant], s[~constant], s=3.5, color=ink, linewidths=0)
        ax.vlines(index[constant], s[constant], 1e-2, color=red, lw=0.6, ls=(0, (2, 2)))
        ax.scatter(index[constant], s[constant], s=26, color=red, marker="v", zorder=5)
        for i in index[constant]:
            left = i < 700
            ax.text(i + (9 if left else -9), s[i] * 1.6, str(i), color=red, fontsize=7.5,
                    ha="left" if left else "right", va="center")
        if constant.any():
            ax.text(len(s) * 0.3, 1.5e-8, "below $10^{-6}$: numerically constant", color=red, fontsize=7.5, ha="center", va="center")
        ax.set_yscale("log")
        ax.set_ylim(1e-9, 0.5)
        ax.set_xlim(-4, len(s) + 3)
        ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2])
        ax.tick_params(length=2, labelsize=7)
        ax.set_ylabel("standard deviation", fontsize=7.5)
        ax.text(0.005, 1.04, "(%s) %s%s" % ("ab"[k], name, "" if constant.any() else ": no constant coordinate"),
                transform=ax.transAxes, fontsize=8, va="bottom")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if k == 1:
            ax.set_xlabel("coordinate of the embedding", fontsize=7.5, labelpad=1)
    ax = fig.add_subplot(grid[2])
    boot = replication[replication.part == "bootstrap"].sort_values("rep")
    for i, det in enumerate(boot.det.values):
        ax.add_patch(Rectangle((i, 0), 0.92, 1, fc=red if det < 0 else "#f2f3f4", ec=ink, lw=0.5))
        ax.text(i + 0.46, 0.5, "−" if det < 0 else "+", ha="center", va="center", fontsize=9, color="white" if det < 0 else ink)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.0, 1.18, "(c) sign of det(A) of the replicated operator in 20 bootstrap resamples, all-mpnet-base-v2, PIT-2015",
            transform=ax.transAxes, fontsize=8, va="bottom")
    save(fig, "fig6_coordinates")


def fig_replication():
    """Fig. 7. Replicated LAG-XAI estimator: determinant, its sign, and the angle."""
    style(**{"font.size": 8})
    r = result("lagxai_replication.csv")
    grid, boot, plain = r[r.part == "grid"], r[r.part == "bootstrap"], r[r.part == "no_rotation"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3), gridspec_kw={"width_ratios": [1.05, 1.0, 1.15]})

    ax = axes[0]
    ax.semilogx(grid.lam_ortho, grid.det.abs(), "o-", color="tab:blue", ms=4)
    ax.axvline(5000, color="0.5", ls=":", lw=1)
    ax.text(5600, 0.08, "published\nsetting", fontsize=7, color="0.3", va="bottom")
    ax.set_xlabel("orthogonal regulariser weight")
    ax.set_ylabel("|det(A)|")
    ax.set_title("(a)", loc="left", fontsize=8.5)

    ax = axes[1]
    counts = [(boot.det > 0).sum(), (boot.det < 0).sum(), (plain.det > 0).sum(), (plain.det < 0).sum()]
    positions = [0, 1, 2.6, 3.6]
    bars = ax.bar(positions, counts, width=0.8, color=["white", "0.75", "white", "0.75"], edgecolor="k")
    for bar, hatch in zip(bars, ["//", "xx", "//", "xx"]):
        bar.set_hatch(hatch)
    for x, value in zip(positions, counts):
        ax.text(x, value + 0.25, str(int(value)), ha="center", fontsize=8)
    ax.set_xticks(positions)
    ax.set_xticklabels(["+", "−", "+", "−"])
    ax.text(0.5, -2.6, "real pairs", ha="center", va="top", fontsize=7.5)
    ax.text(3.1, -2.6, "no rotation", ha="center", va="top", fontsize=7.5)
    ax.set_ylim(0, 13)
    ax.set_yticks([0, 4, 8, 12])
    ax.set_ylabel("runs with this sign of det(A)")
    ax.set_title("(b)", loc="left", fontsize=8.5)

    ax = axes[2]
    published = grid[grid.lam_ortho == 5000].iloc[0]
    groups = [("published setting", "tab:blue", [published.angle_train500, published.angle_heldout]),
              ("bootstrap mean", "tab:orange", [boot.angle_train500.mean(), boot.angle_heldout.mean()]),
              ("no rotation", "tab:green", [plain.angle_train500.mean(), plain.angle_heldout.mean()])]
    width = 0.26
    for k, (label, colour, values) in enumerate(groups):
        x = np.arange(2) + (k - 1) * width
        ax.bar(x, values, width, color=colour, label=label)
        for xi, value in zip(x, values):
            ax.text(xi, value + 0.8, "%.1f" % value, ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(range(2))
    ax.set_xticklabels(["first 500\ntraining pairs", "held-out\nparaphrases"], fontsize=7.5)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("action angle, degrees")
    ax.set_title("(c)", loc="left", fontsize=8.5)
    ax.legend(fontsize=7, frameon=False, loc="upper left", borderaxespad=0.2, labelspacing=0.2)
    fig.tight_layout(w_pad=1.0)
    fig.subplots_adjust(bottom=0.25)
    save(fig, "fig7_replication")


def fig_auc():
    """Fig. 8. Difference of AUC to cosine similarity with 95 % confidence intervals."""
    style(**{"font.family": "Georgia", "font.size": 8})
    detector = result("detector.csv")
    scores = [("resid_affine", "residual of the affine operator", "#7b3294", "o"),
              ("resid_affine_id", "residual of the identity-anchored operator", "#008837", "D"),
              ("supervised_logreg", "supervised logistic regression", "#404040", "s")]
    rows = [(model, corpus) for corpus in cm.CORPORA for model in cm.MODELS]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    for i, (model, corpus) in enumerate(rows):
        base = len(rows) - 1 - i
        for k, (score, label, colour, marker) in enumerate(scores):
            r = detector[(detector.model == model) & (detector.corpus == corpus) & (detector.score == score)].iloc[0]
            y = base + (1 - k) * 0.24
            ax.plot([r.diff_lo, r.diff_hi], [y, y], color=colour, lw=1.1)
            ax.plot(r.diff_vs_cosine, y, marker, color=colour, ms=3.6, label=label if i == 0 else None)
    for j in range(1, 4):
        ax.axhline(len(rows) - 4 * j - 0.5, color="0.7", lw=0.5)
    ax.axvline(0, color="k", lw=0.7)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(["%s, %s" % (CORPUS_NAME[c], MODEL_NAME[m]) for m, c in rows][::-1], fontsize=7.5)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("difference of AUC to cosine similarity, 95 % confidence interval")
    ax.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=1, edgecolor="0.6")
    ax.grid(axis="x", lw=0.3, color="0.85")
    fig.tight_layout()
    save(fig, "fig8_auc")


def fig_outcome():
    """Fig. 9. Check at which each descriptor is rejected, and the synthetic control that passes."""
    style(**{"font.family": "Trebuchet MS", "font.size": 7.5})
    dec = decisions()
    pit_sign = [dec[k]["boot_sign_neg"] for k in ("minilm__pit__live", "mpnet__pit__live", "bge__pit", "e5__pit")]
    stations = [37, 50.5, 64, 77.5]
    end = 93
    headers = ["Check 1\nwell defined", "Check 2\nstable", "Check 3\ndiffers from\nthe references",
               "Check 4\nreproducible,\npredictive", "Admissible\ndescriptor"]
    tracks = [
        ("sign of det, all-MiniLM-L6-v2\nand all-mpnet-base-v2", 0, "#b23a48", "undefined: constant coordinates"),
        ("sign of det on PIT-2015, defined\nor after removal of constants", 1, "#d98324",
         "negative in %d–%d %% of resamples" % (round(100 * min(pit_sign)), round(100 * max(pit_sign)))),
        ("sign of det, other two encoders\non MRPC, PAWS and QQP", 2, "#7a8b2a", "positive, as in the references"),
        ("action angle on MRPC,\nPAWS and QQP", 2, "#2a7f9e", "below the bound of the references"),
        ("action angle\non PIT-2015", 3, "#6a4c93", "lowers held-out $R^2$"),
        ("synthetic control: angle of\na planted rotation of 30°", 4, "#2f7d4f", ""),
    ]
    heights = [41.5, 34.3, 27.1, 19.9, 12.7, 5.5]
    fig = plt.figure(figsize=(WIDTH, 3.55))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    for x, header in zip(stations + [end], headers):
        ax.plot([x, x], [3.5, 45.3], color="#d9dde3", lw=5, solid_capstyle="round", zorder=0)
        ax.text(x, 54.6, header, ha="center", va="top", fontsize=7, fontweight="bold", color="#2b2f36", linespacing=1.0)
    for (label, stop, colour, reason), y in zip(tracks, heights):
        ax.text(1, y, label, ha="left", va="center", fontsize=6.6, color="#2b2f36", linespacing=1.0)
        last = end if stop == 4 else stations[stop]
        ax.plot([31.5, last], [y, y], color=colour, lw=2.6, solid_capstyle="round", zorder=2)
        for k in range(min(stop, 4)):
            ax.add_patch(Circle((stations[k], y), 1.15, fc="white", ec=colour, lw=1.3, zorder=3))
        ax.add_patch(Circle((last, y), 1.5, fc=colour, ec=colour, zorder=3))
        if stop == 4:
            ax.plot([last - 0.8, last - 0.2, last + 0.85], [y - 0.05, y - 0.7, y + 0.7], color="white", lw=1.2, zorder=4)
        else:
            for direction in (1, -1):
                ax.plot([last - 0.75, last + 0.75], [y - direction * 0.5, y + direction * 0.5], color="white", lw=1.1, zorder=4)
            ax.text(last + 2.4, y, reason, ha="left", va="center", fontsize=6.6, color=colour, style="italic")
    ax.plot([0.5, 99.5], [9.1, 9.1], color="#b9c0c9", lw=0.5, ls=(0, (4, 3)))
    save(fig, "fig9_outcome")


FIGURES = {"family": fig_family, "angle": fig_angle, "rotation": fig_rotation, "landscape": fig_landscape,
           "coordinates": fig_coordinates, "replication": fig_replication, "auc": fig_auc, "outcome": fig_outcome}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
