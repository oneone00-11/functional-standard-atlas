"""Fig 2: rank correlation by region, its share of the ceiling, and classification (Results,
second and fifth sections).

A  Pooled rho of SpliceAI, Pangolin and AlphaGenome with its 95% interval, by region
   (results/eval_ext_v3.tsv, SNVs: DerSimonian-Laird over the atlas genes; the number
   of genes from manuscript_summaries_v1).
B  rho / ceiling (results/matched_ceilings_v4.tsv, neutral-variant model; estimable cells
   within the model's range): 3-10 bp, the three splice predictors and the merged score of
   AlphaGenome Atlas; coding and UTR, BayesDel, CADD and AlphaMissense; 11-50 bp, the three
   splice predictors. One point per gene, a bar at the median; the dashed line at 1. The
   Atlas score in BRCA1 (selection_overlap) is drawn as a cross and enters no median.
C  AUROC against the score sets' functional calls (left) and rho on the same rows (right),
   at 3-10 and 11-50 bp, the three splice predictors (results/deposit_call_auroc_v1.tsv):
   one point per gene, a bar at the median; CTCF drawn as a diamond; the dashed line at
   AUROC 0.5.

    PYTHONPATH=src python figures/v6/fig2_correlation.py [--out DIR]
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import style as S
from atlas import paths

ATLAS = "avi"
B_GROUPS = [("splice_3_10", S.SPLICE3 + [ATLAS], "share.splice_3_10.spliceai_ds.genes"),
            ("coding_or_utr", ["bayesdel_addaf", "cadd", "alphamissense"], "share.coding_or_utr.genes"),
            ("splice_11_50", S.SPLICE3, "share.splice_11_50.genes")]


def jitter(n: int, step: float = 0.07) -> np.ndarray:
    return (np.arange(n) - (n - 1) / 2) * step


def points(ax, x0, values, colour, markers, d, **row):
    """Per-gene points, ordered by gene, with a fixed horizontal offset each."""
    offs = jitter(len(values))
    for (g, v), dx, mk in zip(values, offs, markers):
        hollow = mk == "x"
        ax.plot(x0 + dx, v, marker=mk, ms=4.2 if mk != "x" else 4.6, ls="none",
                mfc=colour if not hollow else "none", mec="white" if not hollow else colour,
                mew=0.4 if not hollow else 1.0, zorder=3)
        d.add(gene=g, x=x0 + dx, y=v, marker=mk, filled=not hollow, **row)


def median_bar(ax, x0, v, d, **row):
    ax.plot([x0 - 0.27, x0 + 0.27], [v, v], color="black", lw=1.4, solid_capstyle="butt", zorder=4)
    d.add(element="median", x=x0, y=v, **row)


def build():
    d = S.Data()
    fig = plt.figure(figsize=(S.WIDTH, 21.0 * S.CM))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1.05, 1.05], left=0.085, right=0.985,
                          bottom=0.055, top=0.957, hspace=0.62, wspace=0.28)

    # ---- A: pooled rho by region
    ax = fig.add_subplot(gs[0, 0])
    ev = S.read_tsv("eval_ext")
    ev = ev[(ev["population"] == "snv") & ev["model"].isin(S.SPLICE3)]
    for k, r in enumerate(S.REGIONS):
        for p, dx in zip(S.SPLICE3, (-0.22, 0, 0.22)):
            x = ev[(ev["stratum"] == r) & (ev["model"] == p)].iloc[0]
            ax.errorbar(k + dx, x["pooled_rho"], yerr=[[x["pooled_rho"] - x["ci_lo"]],
                                                       [x["ci_hi"] - x["pooled_rho"]]],
                        fmt="o", ms=4, color=S.COLOUR[p], mec="white", mew=0.4, elinewidth=0.9,
                        capsize=0)
            d.add(panel="A", element="point", region=r, predictor=p, x=k + dx,
                  y=x["pooled_rho"], y_lo=x["ci_lo"], y_hi=x["ci_hi"], filled=True,
                  label=f"k_genes {int(x['k_genes'])}", source=paths.name("eval_ext"))
        kt = S.summary_text(f"rho.pooled.splice3.{r}.k_genes")
        ax.text(k, 1.0, f"{kt} genes", ha="center", va="bottom",
                transform=ax.get_xaxis_transform())
        d.add(panel="A", element="label", region=r, x=k, label=f"{kt} genes",
              source=paths.name("manuscript_summaries"))
    ax.axhline(0, color=S.GREY, lw=0.5, ls=":")
    ax.set_xticks(range(len(S.REGIONS)))
    ax.set_xticklabels(["Coding\nand UTR"] + [S.REGION_LABEL[r] for r in S.REGIONS[1:]])
    ax.set_xlim(-0.5, len(S.REGIONS) - 0.5)
    ax.set_ylim(-0.25, 0.65)
    ax.set_ylabel("Pooled ρ (95% CI)")
    S.panel_label(ax, "A", x=-0.17, y=1.08)

    # the legend, beside A
    lax = fig.add_subplot(gs[0, 1])
    lax.axis("off")
    handles = [Line2D([], [], marker="o", ls="none", ms=5, mfc=S.COLOUR[p], mec="white",
                      label=S.NAME[p])
               for p in S.SPLICE3 + [ATLAS, "bayesdel_addaf", "cadd", "alphamissense"]]
    handles += [Line2D([], [], color="black", lw=1.4, label="Median across genes"),
                Line2D([], [], marker="x", ls="none", ms=5, mec=S.COLOUR[ATLAS], mew=1.0,
                       label="AlphaGenome Atlas, " + S.italic("BRCA1") + "\n(validation set; no median)"),
                Line2D([], [], marker="D", ls="none", ms=4.2, mfc="white", mec="black",
                       label=S.italic("CTCF"))]
    lax.legend(handles=handles, loc="center left", bbox_to_anchor=(-0.1, 0.5), ncol=2,
               handletextpad=0.4, columnspacing=1.0, labelspacing=0.7)

    # ---- B: rho / ceiling
    ax = fig.add_subplot(gs[1, :])
    m = S.read_tsv("matched_ceilings")
    m = m[m["population"] == "snv"]
    entering = (S.true(m["estimable_neutral"]) & S.true(m["neutral_in_range"])
                & m["realisation_neutral"].notna())
    x0, ticks, labels, centres = 0, [], [], []
    for r, preds, gkey in B_GROUPS:
        start = x0
        for p in preds:
            y = m[(m["stratum"] == r) & (m["model"] == p) & entering]
            y = y.set_index("gene").reindex([g for g in S.GENES if g in set(y["gene"])])
            vals = list(zip(y.index, y["realisation_neutral"]))
            marks = ["x" if S.true(y["selection_overlap"]).loc[g] else "o" for g in y.index]
            points(ax, x0, vals, S.COLOUR[p], marks, d, panel="B", element="point", region=r,
                   predictor=p, source=paths.name("matched_ceilings"))
            ok = ~S.true(y["selection_overlap"])
            median_bar(ax, x0, float(y.loc[ok, "realisation_neutral"].median()), d, panel="B",
                       region=r, predictor=p, label=f"genes {int(ok.sum())}",
                       source=paths.name("matched_ceilings"))
            ticks.append(x0)
            labels.append(S.NAME[p])
            x0 += 1
        centres.append(((start + x0 - 1) / 2, r, gkey))
        x0 += 0.8
    for c, r, gkey in centres:
        txt = f"{'Coding and UTR' if r == 'coding_or_utr' else S.REGION_LABEL[r]} ({S.summary_text(gkey)} genes)"
        ax.text(c, 1.02, txt, ha="center", va="bottom", transform=ax.get_xaxis_transform())
        d.add(panel="B", element="label", region=r, x=c, label=txt,
              source=paths.name("manuscript_summaries"))
    ax.axhline(1, color="black", lw=0.7, ls=(0, (3, 2)))
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, x0 - 0.2)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("ρ / ceiling")
    S.panel_label(ax, "B", x=-0.075, y=1.06)

    # ---- C: AUROC and rho on the same rows
    a = S.read_tsv("deposit_call_auroc")
    a = a[a["model"].isin(S.SPLICE3) & a["stratum"].isin(["splice_3_10", "splice_11_50"])
          & a["auroc"].notna() & ~S.true(a["selection_overlap"])]
    for col, (field, ylab, ylim, ref) in enumerate((("auroc", "AUROC", (0.3, 1.0), 0.5),
                                                    ("rho", "ρ", (-0.1, 0.65), 0.0))):
        ax = fig.add_subplot(gs[2, col])
        for k, r in enumerate(["splice_3_10", "splice_11_50"]):
            for p, dx in zip(S.SPLICE3, (-0.27, 0, 0.27)):
                y = a[(a["stratum"] == r) & (a["model"] == p)].set_index("gene")
                y = y.reindex([g for g in S.GENES if g in set(y.index)])
                vals = list(zip(y.index, y[field]))
                marks = ["D" if g == "CTCF" else "o" for g in y.index]
                offs = jitter(len(vals), 0.028)
                for (g, v), o, mk in zip(vals, offs, marks):
                    ax.plot(k + dx + o, v, marker=mk, ls="none", ms=4.0 if mk == "o" else 3.8,
                            mfc=S.COLOUR[p] if mk == "o" else "white",
                            mec="white" if mk == "o" else S.COLOUR[p],
                            mew=0.4 if mk == "o" else 1.0, zorder=3)
                    d.add(panel="C", element="point", gene=g, region=r, predictor=p,
                          group=field, x=k + dx + o, y=v, marker=mk, filled=mk == "o",
                          source=paths.name("deposit_call_auroc"))
                med = float(y[field].median())
                ax.plot([k + dx - 0.11, k + dx + 0.11], [med, med], color="black", lw=1.4,
                        solid_capstyle="butt", zorder=4)
                d.add(panel="C", element="median", region=r, predictor=p, group=field,
                      x=k + dx, y=med, label=f"genes {len(y)}",
                      source=paths.name("deposit_call_auroc"))
            gt = S.summary_text(f"auroc.{r}.genes")
            ax.text(k, 1.0, f"{gt} genes", ha="center", va="bottom",
                    transform=ax.get_xaxis_transform())
            d.add(panel="C", element="label", region=r, group=field, x=k,
                  label=f"{gt} genes", source=paths.name("manuscript_summaries"))
        ax.axhline(ref, color="black" if field == "auroc" else S.GREY, lw=0.7 if field == "auroc" else 0.5,
                   ls=(0, (3, 2)) if field == "auroc" else ":")
        ax.set_xticks([0, 1])
        ax.set_xticklabels([S.REGION_LABEL["splice_3_10"], S.REGION_LABEL["splice_11_50"]])
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylab)
        if col == 0:
            S.panel_label(ax, "C", x=-0.17, y=1.06)
    return fig, d


if __name__ == "__main__":
    raise SystemExit(S.main_figure(build, 2))
