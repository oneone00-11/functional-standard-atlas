"""Fig 5: canonical splice sites and the control classes (Results, sixth section).

A  For each of the twelve genes, three groups of SNVs on Fig 1B's scale,
   (y - t_N) / (t_L - t_N) (results/control_classes_v1.tsv): the neutral class
   (synonymous, SpliceAI delta score below 0.1), the nonsense class and the SNVs at +-1-2
   bp. The atlas genes' SNVs from the score matrix; the additional genes' classes from
   external_coding_consequence_v1 and their +-1-2 bp SNVs from their score table. The
   dashed line at 0.5 is the loss-of-function level; 0 and 1 are the two classes' medians.
B  The nonsense SNVs of RAD51D and BRCA1 along the coding sequence (c. position), on the same
   scale, with the local median: for each variant, the median of the five nonsense SNVs
   before it and the five after it, itself left out (atlas.control_classes.local_median, the
   quantity behind local_corr_nonsense).

    PYTHONPATH=src python figures/v6/fig5_canonical.py [--out DIR]
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

import style as S
from atlas import paths
from atlas.control_classes import NEIGHBOURS, cds_order, local_median
from atlas.error_models import SPLICEAI_NEUTRAL
from atlas.evaluate import classify_region

YLIM = (-1.0, 2.5)
GROUPS = [("neutral", "Neutral class", "white", S.GREY),
          ("nonsense", "Nonsense class", "#555555", "#333333"),
          ("splice_1_2", "±1–2 bp SNVs", S.OKABE_ITO["yellow"], "#7A6E00")]
B_GENES = ["RAD51D", "BRCA1"]
GAP = 250          # c. positions: the local-median line is not drawn across a gap wider than this


def frames() -> pd.DataFrame:
    """Every SNV of the three groups: gene, group, id, hgvs_c, y (scaled), source."""
    cc = S.read_tsv("control_classes").set_index("gene")
    m = pd.read_parquet(paths.path("score_matrix"),
                        columns=["variant_id", "gene", "hgvs_c", "variant_class", "consequence",
                                 "spliceai_ds", "functional_pathogenicity"])
    m = m[(m["variant_class"] == "snv") & m["functional_pathogenicity"].notna()].copy()
    m["region"] = m["hgvs_c"].map(classify_region)
    x = pd.read_parquet(paths.path("external_coding_consequence"),
                        columns=["variant_urn", "gene", "hgvs_c", "consequence", "spliceai_ds",
                                 "functional_pathogenicity"])
    x = x[x["functional_pathogenicity"].notna()].rename(columns={"variant_urn": "variant_id"})
    e = pd.read_parquet(paths.path("external_scores"),
                        columns=["variant_urn", "gene", "hgvs_c", "stratum", "functional_pathogenicity"])
    e = e[e["functional_pathogenicity"].notna()].rename(columns={"variant_urn": "variant_id"})
    parts = []
    for frame, src in ((m, paths.name("score_matrix")), (x, paths.name("external_coding_consequence"))):
        neu = frame[(frame["consequence"] == "synonymous") & (frame["spliceai_ds"] < SPLICEAI_NEUTRAL)]
        non = frame[frame["consequence"] == "nonsense"]
        parts += [neu.assign(group="neutral", source=src), non.assign(group="nonsense", source=src)]
    parts += [m[m["region"] == "splice_1_2"].assign(group="splice_1_2", source=paths.name("score_matrix")),
              e[e["stratum"] == "splice_1_2"].assign(group="splice_1_2", source=paths.name("external_scores"))]
    a = pd.concat(parts, ignore_index=True)[["gene", "group", "variant_id", "hgvs_c",
                                             "functional_pathogenicity", "source"]]
    a["y"] = (a["functional_pathogenicity"] - a["gene"].map(cc["t_N"])) / a["gene"].map(cc["gap"])
    # the classes must be control_classes_v1's
    n = a.groupby(["gene", "group"]).size().unstack()
    if not (n["neutral"].reindex(cc.index).astype(int).eq(cc["n_neutral"]).all()
            and n["nonsense"].reindex(cc.index).astype(int).eq(cc["n_nonsense"]).all()):
        raise ValueError("the classes differ from control_classes_v1.tsv")
    return a


def build():
    d = S.Data()
    a = frames()
    fig = plt.figure(figsize=(S.WIDTH, 15.0 * S.CM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], left=0.085, right=0.99, bottom=0.075,
                          top=0.95, hspace=0.45, wspace=0.22)

    # ---- A
    ax = fig.add_subplot(gs[0, :])
    order = S.ATLAS_GENES + [None] + S.ADDITIONAL_GENES
    centre = {}
    for i, g in enumerate(order):
        if g is None:
            continue
        centre[g] = i
        for k, (grp, label, face, edge) in enumerate(GROUPS):
            v = a[(a["gene"] == g) & (a["group"] == grp)]["y"].to_numpy()
            pos = i + (k - 1) * 0.28
            if len(v) >= 2:
                vp = ax.violinplot([v], positions=[pos], widths=0.26, showextrema=False)
                for b in vp["bodies"]:
                    b.set_facecolor(face)
                    b.set_edgecolor(edge)
                    b.set_linewidth(0.5)
                    b.set_alpha(1.0)
            med = float(np.median(v))
            ax.plot(pos, med, "o", ms=2.4, mfc="black" if grp != "nonsense" else "white",
                    mec="black" if grp != "nonsense" else "white", mew=0.3, zorder=3)
            outside = int(((v < YLIM[0]) | (v > YLIM[1])).sum())
            d.add(panel="A", element="summary", gene=g, group=grp, x=pos, y=med,
                  label=f"n {len(v)}; outside the axis {outside}",
                  source="; ".join(sorted(set(a[(a["gene"] == g) & (a["group"] == grp)]["source"]))))
    for r in a.itertuples():
        d.add(panel="A", element="value", gene=r.gene, group=r.group, label=r.variant_id, y=r.y,
              source=r.source)
    ax.axhline(0.5, color="black", lw=0.7, ls=(0, (3, 2)), zorder=1)
    for yv in (0, 1):
        ax.axhline(yv, color=S.GREY, lw=0.5, ls=":", zorder=1)
    ax.set_xticks([centre[g] for g in S.GENES])
    ax.set_xticklabels(S.GENES, fontstyle="italic")
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(*YLIM)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5])
    ax.set_yticklabels(["−1", "−0.5", "0", "0.5", "1", "1.5", "2", "2.5"])
    ax.set_ylabel("Scaled functional score")
    n12 = S.summary_text("controls.genes")
    ax.text(0.0, 1.03, f"{n12} genes", transform=ax.transAxes, ha="left", va="bottom")
    d.add(panel="A", element="label", label=f"{n12} genes", source=paths.name("manuscript_summaries"))
    ax.legend(handles=[Patch(facecolor=f, edgecolor=e, lw=0.6, label=l) for _, l, f, e in GROUPS]
              + [Line2D([], [], color="black", lw=0.7, ls=(0, (3, 2)), label="Loss-of-function level")],
              loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=4, handlelength=1.4,
              columnspacing=1.2)
    S.panel_label(ax, "A", x=-0.075, y=1.03)

    # ---- B
    cc = S.read_tsv("control_classes").set_index("gene")
    for j, g in enumerate(B_GENES):
        ax = fig.add_subplot(gs[1, j])
        non = a[(a["gene"] == g) & (a["group"] == "nonsense")].sort_values("variant_id", kind="stable")
        o = cds_order(non["hgvs_c"])
        non = non.iloc[o]
        pos = non["hgvs_c"].str.extract(r"^c\.(\d+)")[0].astype(int).to_numpy()
        y = non["y"].to_numpy()
        loc = local_median(y, NEIGHBOURS)
        ax.plot(pos, y, "o", ms=2.8, mfc="#555555", mec="white", mew=0.3, ls="none", zorder=2)
        brk = np.where(np.diff(pos) > GAP)[0]
        lx = np.insert(pos.astype(float), brk + 1, np.nan)
        ly = np.insert(loc, brk + 1, np.nan)
        ax.plot(lx, ly, color="black", lw=1.0, zorder=3)
        ax.axhline(1, color=S.GREY, lw=0.5, ls=":")
        ax.axhline(0.5, color="black", lw=0.7, ls=(0, (3, 2)))
        ax.axhline(0, color=S.GREY, lw=0.5, ls=":")
        for p, v, lm, vid in zip(pos, y, loc, non["variant_id"]):
            d.add(panel="B", element="nonsense", gene=g, group=vid, x=p, y=v, y_lo=lm,
                  label="y_lo = the local median", source="; ".join(sorted(set(non["source"]))))
        ax.set_ylim(*YLIM)
        ax.set_yticks([-1, 0, 0.5, 1, 2])
        ax.set_yticklabels(["−1", "0", "0.5", "1", "2"])
        ax.set_xlabel("Coding position (c.)")
        if j == 0:
            ax.set_ylabel("Scaled functional score")
            S.panel_label(ax, "B", x=-0.17, y=1.05)
        nn = int(cc.at[g, "n_nonsense"])
        ax.text(0.02, 0.98, f"{S.italic(g)}, {nn:,} nonsense SNVs", transform=ax.transAxes,
                ha="left", va="top")
        d.add(panel="B", element="label", gene=g, label=f"{nn} nonsense SNVs",
              source=paths.name("control_classes"))
        if j == 0:
            ax.legend(handles=[Line2D([], [], marker="o", ls="none", ms=3, mfc="#555555",
                                      mec="white", label="Nonsense SNV"),
                               Line2D([], [], color="black", lw=1.0,
                                      label=f"Local median ({NEIGHBOURS} before, {NEIGHBOURS} after)")],
                      loc="lower left", bbox_to_anchor=(0.0, 0.0))
    return fig, d


if __name__ == "__main__":
    raise SystemExit(S.main_figure(build, 5))
