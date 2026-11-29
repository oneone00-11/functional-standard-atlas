"""Fig 3: the rank-scale ceiling, its concept, self-test and validation (Results, third
section).

A  The ceiling of an error-free measurement when a fraction q of the variants share one
   true value: on the rank scale sqrt(1 - q^3), on the variance scale 1. The point at
   q = 0.85 carries manuscript_summaries_v1's text. Shaded: q = 1 - the share of SNVs the
   score sets call abnormal (results/deposit_classes_v1.tsv), its range over the nine genes
   with calls, for coding and UTR and for 11-50 bp.
B  The self-test with known truth (results/rank_ceiling_selftest_v3.json, data_sets, and
   .tsv): ten settings, two errors x five cases, eight data sets each; the true ceiling of
   each data set against its estimate, and each setting's mean; the diagonal. The four
   settings without effect are drawn hollow.
C  The validation against replicates (results/rank_ceiling_validation_v1.tsv): the 15 rows
   the acceptance applies to; the observed Spearman rho between single replicates against
   the prediction from combined scores and errors (filled: the acceptance prediction;
   hollow: each variant's standard error as deposited); the diagonal and a band of +-0.10.

    PYTHONPATH=src python figures/v6/fig3_ceiling.py [--out DIR]
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style as S
from atlas import paths

ERROR_MARK = {"gaussian": "o", "heavy_tailed": "^"}
ERROR_NAME = {"gaussian": "Gaussian errors", "heavy_tailed": "Heavy-tailed errors"}
CASE_COLOUR = {"sparse_15pct": "#000000", "sparse_3pct": "#000000", "continuous": "#000000",
               "no_effect": "#000000", "no_effect_n300": "#000000"}
BAND = 0.10


def build():
    d = S.Data()
    fig = plt.figure(figsize=(S.WIDTH, 8.4 * S.CM))
    gs = fig.add_gridspec(1, 3, left=0.085, right=0.99, bottom=0.33, top=0.91, wspace=0.45)

    # ---- A: the concept
    ax = fig.add_subplot(gs[0, 0])
    dc = S.read_tsv("deposit_classes")
    bands = []
    for r, shade in (("coding_or_utr", "#E3E3E3"), ("splice_11_50", "#C8C8C8")):
        x = dc[dc["stratum"] == r]["share_abnormal"]
        lo, hi = 1 - x.max(), 1 - x.min()
        ax.axvspan(lo, hi, color=shade, lw=0, zorder=0)
        bands.append((r, lo, hi, shade, len(x)))
        d.add(panel="A", element="band", region=r, x=lo, y=hi,
              label=f"q from 1 - share_abnormal, {len(x)} genes",
              source=paths.name("deposit_classes"))
    q = np.linspace(0, 1, 401)
    ax.plot(q, np.sqrt(1 - q ** 3), color="black", lw=1.2, zorder=2)
    ax.plot([0, 1], [1, 1], color=S.GREY, lw=1.0, ls=(0, (3, 2)), zorder=2)
    for qi, yi in zip(q[::40], np.sqrt(1 - q[::40] ** 3)):
        d.add(panel="A", element="curve_rank", x=qi, y=yi, label="sqrt(1 - q^3)", source="formula")
    q85 = 0.85
    t85 = S.summary_text("concept.sqrt_1_minus_q3.q_0_85")
    ax.plot(q85, float(t85), "o", ms=4, color="black", zorder=3)
    ax.annotate(t85, (q85, float(t85)), xytext=(-6, -2), textcoords="offset points",
                ha="right", va="top")
    ax.plot([q85, q85], [0, float(t85)], color="black", lw=0.5, ls=":")
    d.add(panel="A", element="point", x=q85, y=float(t85), label=t85,
          source=paths.name("manuscript_summaries"))
    for r, lo, hi, shade, n in bands:
        ax.text((lo + hi) / 2, 0.975, "Coding\nand UTR" if r == "coding_or_utr" else S.REGION_LABEL[r],
                rotation=90, ha="center", va="top", fontsize=S.FONT, linespacing=0.95)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Fraction without effect, q")
    ax.set_ylabel("Ceiling, error-free measurement")
    ax.legend(handles=[Line2D([], [], color="black", lw=1.2, label="Rank scale, √(1 − q³)"),
                       Line2D([], [], color=S.GREY, lw=1.0, ls=(0, (3, 2)), label="Variance scale")],
              loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, handlelength=2.2)
    S.panel_label(ax, "A", x=-0.28, y=1.03)

    # ---- B: the self-test with known truth
    ax = fig.add_subplot(gs[0, 1])
    js = json.loads(paths.path("rank_ceiling_selftest_summary").read_text())
    ds = [x for x in js["data_sets"] if x["part"] == "known_truth"]
    st = S.read_tsv("rank_ceiling_selftest")
    st = st[st["part"] == "known_truth"]
    ax.plot([0, 1], [0, 1], color=S.GREY, lw=0.6, zorder=0)
    for x in ds:
        signal = not x["case"].startswith("no_effect")
        ax.plot(x["truth"], x["estimate"], marker=ERROR_MARK[x["error"]], ms=2.6, ls="none",
                mfc=CASE_COLOUR[x["case"]] if signal else "none", mec=CASE_COLOUR[x["case"]],
                mew=0.5, zorder=2)
        d.add(panel="B", element="data_set", group=f"{x['error']} {x['case']}",
              x=x["truth"], y=x["estimate"], filled=signal, marker=ERROR_MARK[x["error"]],
              label=f"rep {x['rep']}", source=paths.name("rank_ceiling_selftest_summary"))
    for r in st.itertuples():
        signal = not r.case.startswith("no_effect")
        ax.plot(r.truth_mean, r.estimate_mean, marker=ERROR_MARK[r.error], ms=5.5, ls="none",
                mfc=CASE_COLOUR[r.case] if signal else "white", mec="black" if signal else CASE_COLOUR[r.case],
                mew=0.8, zorder=3)
        d.add(panel="B", element="mean", group=f"{r.error} {r.case}", x=r.truth_mean,
              y=r.estimate_mean, filled=signal, marker=ERROR_MARK[r.error],
              label=f"data sets {int(r.datasets)}", source=paths.name("rank_ceiling_selftest"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("True ceiling")
    ax.set_ylabel("Estimated ceiling")
    sig = S.summary_text("selftest.signal.cases")
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", ms=4, mfc="black", mec="black",
                              label=f"With signal ({sig} settings)"),
                       Line2D([], [], marker="o", ls="none", ms=4, mfc="none", mec="black",
                              label="Without effect"),
                       Line2D([], [], marker="o", ls="none", ms=4, mfc="black", mec="black",
                              label=ERROR_NAME["gaussian"]),
                       Line2D([], [], marker="^", ls="none", ms=4, mfc="black", mec="black",
                              label=ERROR_NAME["heavy_tailed"]),
                       Line2D([], [], marker="o", ls="none", ms=2.6, mfc="black", mec="black",
                              label="Data set"),
                       Line2D([], [], marker="o", ls="none", ms=5.5, mfc="black", mec="black",
                              label="Mean of a setting")],
              loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, columnspacing=0.8,
              handletextpad=0.2)
    S.panel_label(ax, "B", x=-0.28, y=1.03)

    # ---- C: the validation against replicates
    ax = fig.add_subplot(gs[0, 2])
    v = S.read_tsv("rank_ceiling_validation")
    v = v[S.true(v["acceptance_applies"])]
    xx = np.array([0, 1])
    ax.fill_between(xx, xx - BAND, xx + BAND, color="#EBEBEB", lw=0, zorder=0)
    ax.plot(xx, xx, color=S.GREY, lw=0.6, zorder=1)
    for r in v.itertuples():
        ax.plot(r.r_obs, r.pred_replicate, "o", ms=4, mfc="black", mec="white", mew=0.4, zorder=3)
        d.add(panel="C", element="point", group=r.experiment, region=r.stratum, x=r.r_obs,
              y=r.pred_replicate, filled=True, label="pred_replicate",
              source=paths.name("rank_ceiling_validation"))
        if np.isfinite(r.pred_per_variant):
            ax.plot(r.r_obs, r.pred_per_variant, "o", ms=4, mfc="white", mec="black", mew=0.7, zorder=2)
            d.add(panel="C", element="point", group=r.experiment, region=r.stratum,
                  x=r.r_obs, y=r.pred_per_variant, filled=False, label="pred_per_variant",
                  source=paths.name("rank_ceiling_validation"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Observed ρ between replicates")
    ax.set_ylabel("Predicted ρ")
    n = S.summary_text("validation.rows")
    ax.text(0.03, 0.97, f"{n} sets", transform=ax.transAxes, ha="left", va="top")
    d.add(panel="C", element="label", label=f"{n} sets", source=paths.name("manuscript_summaries"))
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", ms=4, mfc="black", mec="white",
                              label="Pooled error scale (acceptance)"),
                       Line2D([], [], marker="o", ls="none", ms=4, mfc="white", mec="black",
                              label="Each variant's SE as deposited"),
                       Patch(facecolor="#EBEBEB", label="±0.10")],
              loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1)
    S.panel_label(ax, "C", x=-0.28, y=1.03)
    return fig, d


if __name__ == "__main__":
    raise SystemExit(S.main_figure(build, 3))
