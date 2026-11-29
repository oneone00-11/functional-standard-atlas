"""Fig 4: the ceiling by gene and region (Results, fourth section).

The nine genes with error information (the atlas genes, then the additional genes, each in
alphabetical order) x the five regions; SNVs, the layer tables' main rows
(results/reliability_v4.tsv, results/external_reliability_v4.tsv; TP53 aside). Each cell:
the neutral-variant model's point estimate and its 95% bootstrap interval (1,000
resamples), the no-signal floor (the 95th percentile of 500 null data sets, a short
vertical bar) and the variance-scale ceiling (a hollow diamond). Filled where the ceiling
is estimable (the interval's lower bound above the floor), hollow where it is not. The
+-1-2 bp column is grey: every set there lies outside the neutral-variant model's range.
A cell without a row (fewer than 30 SNVs, or none) is left empty. The deposited-error
model's ceilings are in S3 Table, not here.

    PYTHONPATH=src python figures/v6/fig4_ceilings.py [--out DIR]
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style as S
from atlas import paths

GENE_KEY = {"coding_or_utr": "ceiling.coding_or_utr.genes",
            "splice_1_2": "canonical.sensitivity.genes",
            "splice_3_10": "atlas.genes_error_information",
            "splice_11_50": "ceiling.splice_11_50.genes",
            "splice_deep": "ceiling.splice_deep.genes"}
OUT_BG = "#EDEDED"


def layer() -> pd.DataFrame:
    lay = pd.concat([S.read_tsv("reliability").assign(source=paths.name("reliability")),
                     S.read_tsv("external_reliability").assign(source=paths.name("external_reliability"))],
                    ignore_index=True)
    return lay[(lay["population"] == "snv") & (lay["gene"] != "TP53")
               & (lay["role"].fillna("main") == "main")]


def build():
    d = S.Data()
    lay = layer()
    genes_with_error = [g for g in S.GENES if g in set(lay["gene"])]
    core = [g for g in genes_with_error if g in S.ATLAS_GENES]
    ext = [g for g in genes_with_error if g in S.ADDITIONAL_GENES]
    rows = core + [None] + ext
    ypos = {g: i for i, g in enumerate(rows) if g is not None}

    fig = plt.figure(figsize=(S.WIDTH, 9.8 * S.CM))
    gs = fig.add_gridspec(1, len(S.REGIONS), left=0.085, right=0.99, bottom=0.30, top=0.885,
                          wspace=0.12)
    for j, r in enumerate(S.REGIONS):
        ax = fig.add_subplot(gs[0, j])
        x = lay[lay["stratum"] == r].set_index("gene")
        out_of_range = not S.true(x["neutral_in_range"]).any()
        if out_of_range:
            ax.set_facecolor(OUT_BG)
        for g, row in x.iterrows():
            y = ypos[g]
            est = bool(S.true(pd.Series([row["estimable_neutral"]])).iloc[0])
            inr = bool(S.true(pd.Series([row["neutral_in_range"]])).iloc[0])
            colour = "black" if inr else S.GREY
            ax.plot([row["ceiling_neutral_lo"], row["ceiling_neutral_hi"]], [y, y], color=colour,
                    lw=1.0, zorder=2)
            ax.plot(row["ceiling_neutral"], y, "o", ms=4.2, mfc=colour if est else "white",
                    mec=colour, mew=0.8, zorder=4)
            ax.plot(row["floor_neutral"], y, marker="|", ms=6.5, mew=1.1, color=colour, zorder=3)
            ax.plot(row["ceiling_v2"], y, marker="D", ms=3.6, mfc="none", mec=colour, mew=0.7,
                    zorder=3)
            d.add(panel="", element="ceiling", gene=g, region=r, x=row["ceiling_neutral"], y=y,
                  y_lo=row["ceiling_neutral_lo"], y_hi=row["ceiling_neutral_hi"], filled=est,
                  label=f"in_range {inr}; n {int(row['n'])}", source=row["source"])
            d.add(panel="", element="floor", gene=g, region=r, x=row["floor_neutral"], y=y,
                  source=row["source"])
            d.add(panel="", element="variance_scale", gene=g, region=r, x=row["ceiling_v2"], y=y,
                  source=row["source"])
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.set_xlim(-0.03, 1.05)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.grid(axis="x", color="#E0E0E0", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.set_yticks([ypos[g] for g in genes_with_error])
        if j == 0:
            ax.set_yticklabels(genes_with_error, fontstyle="italic")
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        k = S.summary_text(GENE_KEY[r])
        if int(k) != len(x):
            raise ValueError(f"{r}: {len(x)} rows, the summary says {k}")
        ax.set_title(f"{S.REGION_LABEL[r]}\n{k} genes", fontsize=S.FONT, pad=4)
        d.add(panel="", element="label", region=r, label=f"{k} genes",
              source=paths.name("manuscript_summaries"))
    fig.text(0.537, 0.205, "Ceiling", ha="center", va="center")
    handles = [Line2D([], [], marker="o", ls="none", ms=4.2, mfc="black", mec="black",
                      label="Ceiling, estimable"),
               Line2D([], [], marker="o", ls="none", ms=4.2, mfc="white", mec="black",
                      label="Ceiling, not estimable"),
               Line2D([], [], color="black", lw=1.0, label="95% interval"),
               Line2D([], [], marker="|", ls="none", ms=6.5, mew=1.1, color="black",
                      label="No-signal floor"),
               Line2D([], [], marker="D", ls="none", ms=3.6, mfc="none", mec="black",
                      label="Variance scale"),
               Patch(facecolor=OUT_BG, edgecolor="none",
                     label="Outside the neutral-variant model's range")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.537, 0.0),
               columnspacing=1.6, handletextpad=0.4)
    return fig, d


if __name__ == "__main__":
    raise SystemExit(S.main_figure(build, 4))
