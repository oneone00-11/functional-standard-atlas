"""Fig 1: the composition of the atlas (Results, first section).

A  SNVs of each gene in each region (results/manuscript_summaries_v1.tsv, snv_count.*): the
   seven atlas genes, then the five additional genes, each in alphabetical order. The
   additional genes' coding and UTR SNVs are hatched: they serve to estimate ceilings and
   to define the control classes only.
B  Functional scores by region on one scale, (y - t_N) / (t_L - t_N) with t_N and t_L the
   gene's neutral and nonsense medians (results/control_classes_v1.tsv): 0 the neutral
   median, 1 the nonsense median, the dashed line at 0.5 the loss-of-function level. The
   SNVs of the atlas, pooled: the atlas genes' SNVs in every region (the score matrix) and
   the additional genes' intronic SNVs (their score table); the additional genes' coding
   and UTR SNVs, A's hatched cells, are not drawn. The number above each violin is
   manuscript_summaries_v1's text (atlas.snvs_by_region.*), checked against the SNVs drawn.

    PYTHONPATH=src python figures/v6/fig1_atlas.py [--out DIR]
"""
from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

import style as S
from atlas import paths
from atlas.evaluate import classify_region

YLIM = (-1.0, 2.5)


def counts() -> pd.DataFrame:
    t = pd.read_csv(paths.path("manuscript_summaries"), sep="\t", dtype=str,
                    keep_default_na=False)
    t = t[t["key"].str.startswith("snv_count.")].copy()
    t[["gene", "region"]] = t["key"].str.split(".", expand=True)[[1, 2]]
    t["n"] = t["value"].astype(int)
    return t[["gene", "region", "n", "text"]]


def scaled_scores() -> pd.DataFrame:
    cc = S.read_tsv("control_classes").set_index("gene")
    m = pd.read_parquet(paths.path("score_matrix"),
                        columns=["variant_id", "gene", "hgvs_c", "variant_class",
                                 "functional_pathogenicity"])
    m = m[m["variant_class"] == "snv"].copy()
    m["region"] = m["hgvs_c"].map(classify_region)
    m = m.rename(columns={"variant_id": "id"})[["id", "gene", "region", "functional_pathogenicity"]]
    e = pd.read_parquet(paths.path("external_scores"),
                        columns=["variant_urn", "gene", "stratum", "functional_pathogenicity"])
    e = e.rename(columns={"variant_urn": "id", "stratum": "region"})
    a = pd.concat([m, e], ignore_index=True)
    a = a[a["functional_pathogenicity"].notna()].copy()
    a["z"] = (a["functional_pathogenicity"] - a["gene"].map(cc["t_N"])) / a["gene"].map(cc["gap"])
    a["source"] = np.where(a["gene"].isin(S.ATLAS_GENES), paths.name("score_matrix"),
                           paths.name("external_scores"))
    return a


def build():
    d = S.Data()
    fig = plt.figure(figsize=(S.WIDTH, 9.8 * S.CM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1], left=0.185, right=0.985, bottom=0.255,
                          top=0.905, wspace=0.30)

    # ---- A: the counts
    ax = fig.add_subplot(gs[0, 0])
    c = counts()
    rows = S.ATLAS_GENES + [None] + S.ADDITIONAL_GENES
    norm = mcolors.LogNorm(vmin=10, vmax=10000)
    cmap = plt.get_cmap("Blues")
    for i, g in enumerate(rows):
        if g is None:
            continue
        for j, r in enumerate(S.REGIONS):
            row = c[(c["gene"] == g) & (c["region"] == r)].iloc[0]
            n = int(row["n"])
            colour = "white" if n == 0 else cmap(norm(max(n, 10)))
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=colour, edgecolor="white", lw=1.0))
            hatched = g in S.ADDITIONAL_GENES and r == "coding_or_utr"
            if hatched:
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor="none", edgecolor="#FFFFFF",
                                       hatch="////", lw=0))
            lum = np.dot(mcolors.to_rgb(colour), [0.299, 0.587, 0.114])
            ax.text(j + 0.5, i + 0.5, row["text"], ha="center", va="center",
                    color="black" if hatched or lum >= 0.5 else "white",
                    bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none")
                    if hatched else None)
            d.add(panel="A", element="cell", gene=g, region=r, y=n, label=row["text"],
                  marker="hatched" if hatched else "", source=paths.name("manuscript_summaries"))
    ax.set_xlim(0, len(S.REGIONS))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(S.REGIONS)) + 0.5)
    ax.set_xticklabels(["Coding\nand UTR"] + [S.REGION_LABEL[r] for r in S.REGIONS[1:]])
    ax.set_yticks([i + 0.5 for i, g in enumerate(rows) if g is not None])
    ax.set_yticklabels([g for g in rows if g is not None], fontstyle="italic")
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    for y0, y1, text in ((0, len(S.ATLAS_GENES), "Atlas genes"),
                         (len(S.ATLAS_GENES) + 1, len(rows), "Additional genes")):
        ax.plot([-0.215, -0.215], [y0 + 0.15, y1 - 0.15], color="black", lw=0.6,
                transform=ax.get_yaxis_transform(), clip_on=False)
        ax.text(-0.245, (y0 + y1) / 2, text, rotation=90, ha="center", va="center",
                transform=ax.get_yaxis_transform(), clip_on=False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.185, 0.095, 0.24, 0.022])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("SNVs (log scale; 0 white)")
    cb.set_ticks([10, 100, 1000, 10000], labels=["10", "100", "1,000", "10,000"])
    cb.outline.set_linewidth(0.5)
    fig.legend(handles=[Patch(facecolor=cmap(norm(3000)), edgecolor="white", hatch="////",
                              label="Ceilings and\ncontrol classes only")],
               loc="lower left", bbox_to_anchor=(0.445, 0.06), handlelength=1.6)
    S.panel_label(ax, "A", x=-0.30, y=1.02)

    # ---- B: the scores on one scale
    ax = fig.add_subplot(gs[0, 1])
    a = scaled_scores()
    data = [a[a["region"] == r]["z"].to_numpy() for r in S.REGIONS]
    parts = ax.violinplot(data, positions=range(len(S.REGIONS)), widths=0.8, showextrema=False)
    for b in parts["bodies"]:
        b.set_facecolor(S.LIGHT)
        b.set_edgecolor(S.GREY)
        b.set_linewidth(0.5)
        b.set_alpha(1.0)
    for k, (r, v) in enumerate(zip(S.REGIONS, data)):
        q1, med, q3 = np.quantile(v, [0.25, 0.5, 0.75])
        ax.plot([k, k], [q1, q3], color="black", lw=2.2, solid_capstyle="butt")
        ax.plot(k, med, "o", ms=3.2, mfc="white", mec="black", mew=0.6)
        nt = S.summary_text(f"atlas.snvs_by_region.{r}")
        if int(nt.replace(",", "")) != len(v):
            raise ValueError(f"B, {r}: {len(v)} SNVs drawn, the summary says {nt}")
        ax.text(k, 1.015, nt, ha="center", va="bottom",
                transform=ax.get_xaxis_transform(), clip_on=False)
        d.add(panel="B", element="label", region=r, x=k, label=nt,
              source=paths.name("manuscript_summaries"))
        outside = int(((v < YLIM[0]) | (v > YLIM[1])).sum())
        d.add(panel="B", element="summary", region=r, x=k, y=med, y_lo=q1, y_hi=q3,
              label=f"n {len(v)}; outside the axis {outside}",
              source="; ".join(sorted(set(a[a["region"] == r]["source"]))))
    for row in a.itertuples():
        d.add(panel="B", element="value", gene=row.gene, region=row.region, group=row.id,
              y=row.z, source=row.source)
    ax.axhline(0.5, color="black", lw=0.7, ls=(0, (3, 2)))
    for yv in (0, 1):
        ax.axhline(yv, color=S.GREY, lw=0.5, ls=":")
    ax.text(len(S.REGIONS) - 0.45, 0.5, "Loss-of-function\nlevel", ha="right", va="bottom",
            fontsize=S.FONT)
    ax.set_ylim(*YLIM)
    ax.set_xlim(-0.6, len(S.REGIONS) - 0.4)
    ax.set_xticks(range(len(S.REGIONS)))
    ax.set_xticklabels(["Coding\nand UTR"] + [S.REGION_LABEL[r] for r in S.REGIONS[1:]])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5])
    ax.set_yticklabels(["−1", "−0.5", "0", "0.5", "1", "1.5", "2", "2.5"])
    ax.set_ylabel("Scaled functional score")
    ax.text(-0.02, 1.015, "SNVs", ha="right", va="bottom", fontsize=S.FONT,
            transform=ax.transAxes, clip_on=False)
    S.panel_label(ax, "B", x=-0.26, y=1.02)
    return fig, d


if __name__ == "__main__":
    raise SystemExit(S.main_figure(build, 1))
