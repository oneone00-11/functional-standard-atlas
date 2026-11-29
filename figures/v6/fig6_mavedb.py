"""Fig 6: reliability information across MaveDB (Results, eighth section).

Groups, as in results/mavedb_ceilings_v2.tsv: the protease-resistance stability platform,
whatever the target; otherwise human score sets (a human target); otherwise score sets of
other natural targets (the survey's platform and human columns,
results/mavedb_survey_v2.tsv). The legend's words: atlas.manuscript_names.

A  The accounting: every published score set; those with a per-variant error column or
   replicates that reproduce the score, which are the ceiling candidates; those with a
   usable ceiling (status ok). Each bar split by group, each segment checked against
   manuscript_summaries_v1's row; the totals carry its text.
B  The 820 score sets with a usable ceiling: the variance-scale ceiling (ceiling_v2)
   against the rank-scale one (ceiling_rank_own, the point estimate;
   results/mavedb_rank_ceilings_v1.tsv); the diagonal. Rings: score sets whose title names
   saturation genome editing; crosses: score sets estimated from replicates.
C  The 673 human score sets estimated from an error column: the cumulative distribution
   of each ceiling; the vertical line at 0.90, with the shares below it from
   manuscript_summaries_v1.

    PYTHONPATH=src python figures/v6/fig6_mavedb.py [--out DIR]
"""
from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style as S
from atlas import paths
from atlas.manuscript_names import MAVEDB_GROUP_LABEL

GROUPS = [("human", MAVEDB_GROUP_LABEL["human"], S.OKABE_ITO["blue"]),
          ("other_natural", MAVEDB_GROUP_LABEL["other_natural"], S.OKABE_ITO["orange"]),
          ("designed_stability", MAVEDB_GROUP_LABEL["designed_stability"], "#9A9A9A")]
SEGMENT_KEY = ["mavedb.published.{}", "mavedb.ceilings.candidates.{}", "mavedb.ceilings.ok.{}"]
SGE = re.compile(r"SGE|saturation genome editing", re.I)
THRESHOLD = 0.90


def build():
    d = S.Data()
    fig = plt.figure(figsize=(S.WIDTH, 8.6 * S.CM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], left=0.13, right=0.985, bottom=0.30,
                          top=0.90, wspace=0.42)

    # ---- A: the accounting
    ax = fig.add_subplot(gs[0, 0])
    sv = S.read_tsv("mavedb_survey")
    sv["grp"] = np.where(sv["platform"].astype(str) == "designed_stability", "designed_stability",
                         np.where(S.true(sv["human"]), "human", "other_natural"))
    c = S.read_tsv("mavedb_ceilings")
    stages = [("Published", sv, "mavedb.published", paths.name("mavedb_survey")),
              ("Error information\n(candidates)", sv[sv["permits"].isin(["errors", "replicates"])],
               "mavedb.permit", paths.name("mavedb_survey")),
              ("Usable ceiling", c[c["status"] == "ok"].rename(columns={"stratum": "grp"}),
               "mavedb.ceilings.ok", paths.name("mavedb_ceilings"))]
    cand = c.set_index("urn")["stratum"]
    perm = sv[sv["permits"].isin(["errors", "replicates"])]
    if not (perm.set_index("urn")["grp"].sort_index().equals(cand.sort_index())):
        raise ValueError("the survey's groups differ from mavedb_ceilings_v2's strata")
    for i, (label, frame, key, src) in enumerate(stages):
        left = 0
        counts = frame["grp"].value_counts()
        for g, gl, colour in GROUPS:
            n = int(counts.get(g, 0))
            want = S.summary_text(SEGMENT_KEY[i].format(g))
            if int(want.replace(",", "")) != n:
                raise ValueError(f"A, {label}, {g}: {n} drawn, the summary says {want}")
            ax.barh(i, n, left=left, color=colour, edgecolor="white", lw=0.6, height=0.62)
            d.add(panel="A", element="segment", group=g, region=label.replace("\n", " "),
                  x=left, y=n, source=src)
            left += n
        total = S.summary_text(key)
        if int(total.replace(",", "")) != left:
            raise ValueError(f"{label}: {left} drawn, the summary says {total}")
        ax.text(left + 40, i, total, ha="left", va="center")
        d.add(panel="A", element="total", region=label.replace("\n", " "), y=left, label=total,
              source=paths.name("manuscript_summaries"))
    ax.set_yticks(range(len(stages)))
    ax.set_yticklabels([s[0] for s in stages])
    ax.set_ylim(len(stages) - 0.5, -0.5)
    ax.set_xlim(0, 3300)
    ax.set_xticks([0, 1000, 2000, 3000])
    ax.set_xticklabels(["0", "1,000", "2,000", "3,000"])
    ax.set_xlabel("Score sets")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


    # ---- B: the two scales
    ax = fig.add_subplot(gs[0, 1])
    r = S.read_tsv("mavedb_rank_ceilings")
    ok = r[(r["status"] == "ok") & S.true(r["reproduces_v2"])]
    ax.plot([0, 1], [0, 1], color=S.GREY, lw=0.6, zorder=1)
    for g, gl, colour in reversed(GROUPS):
        x = ok[ok["stratum"] == g]
        ax.plot(x["ceiling_v2"], x["ceiling_rank_own"], "o", ms=2.6, mfc=colour, mec="white",
                mew=0.2, ls="none", zorder=2)
        for row in x.itertuples():
            d.add(panel="B", element="score_set", group=g, label=row.urn, x=row.ceiling_v2,
                  y=row.ceiling_rank_own, source=paths.name("mavedb_rank_ceilings"))
    sge = ok[ok["title"].astype(str).str.contains(SGE)]
    rep = ok[ok["method"] == "replicates"]
    ax.plot(sge["ceiling_v2"], sge["ceiling_rank_own"], "o", ms=5.6, mfc="none", mec="black",
            mew=0.8, ls="none", zorder=4)
    ax.plot(rep["ceiling_v2"], rep["ceiling_rank_own"], "x", ms=3.6, mec="black", mew=0.8,
            ls="none", zorder=5)
    for row in sge.itertuples():
        d.add(panel="B", element="sge", label=row.urn, x=row.ceiling_v2, y=row.ceiling_rank_own,
              marker="ring", source=paths.name("mavedb_rank_ceilings"))
    for row in rep.itertuples():
        d.add(panel="B", element="replicates", label=row.urn, x=row.ceiling_v2,
              y=row.ceiling_rank_own, marker="x", source=paths.name("mavedb_rank_ceilings"))
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal")
    ax.set_xlabel("Variance-scale ceiling")
    ax.set_ylabel("Rank-scale ceiling")
    n = S.summary_text("mavedb.ceilings.ok")
    if int(n.replace(",", "")) != len(ok):
        raise ValueError("B: the score sets drawn differ from the summary")
    ax.text(0.03, 0.97, f"{n} score sets", transform=ax.transAxes, ha="left", va="top")
    d.add(panel="B", element="label", label=f"{n} score sets", source=paths.name("manuscript_summaries"))


    # ---- C: the human score sets from an error column
    ax = fig.add_subplot(gs[0, 2])
    h = ok[(ok["stratum"] == "human") & (ok["method"] != "replicates")]
    for col, colour, ls, key in (("ceiling_v2", S.GREY, (0, (3, 2)), "mavedb.rank.human.variance_below_0_90"),
                                 ("ceiling_rank_own", "black", "-", "mavedb.rank.human.rank_below_0_90")):
        v = np.sort(h[col].to_numpy())
        yv = np.arange(1, len(v) + 1) / len(v)
        ax.step(np.concatenate([[0], v]), np.concatenate([[0], yv]), where="post", color=colour,
                ls=ls, lw=1.1)
        share = float(np.mean(v < THRESHOLD))
        txt = S.summary_text(key)
        if abs(100 * share - float(txt[:-1])) > 0.5:
            raise ValueError(f"C: {col} below {THRESHOLD}: {share} against {txt}")
        ax.plot(THRESHOLD, share, "o", ms=3.4, color=colour, zorder=4)
        ax.annotate(txt, (THRESHOLD, share), xytext=(-5, 3), textcoords="offset points",
                    ha="right", va="bottom")
        d.add(panel="C", element="share_below_0_90", group=col, x=THRESHOLD, y=share, label=txt,
              source=paths.name("manuscript_summaries"))
        for xi, yi in zip(v, yv):
            d.add(panel="C", element="ecdf", group=col, x=xi, y=yi,
                  source=paths.name("mavedb_rank_ceilings"))
    ax.axvline(THRESHOLD, color="black", lw=0.6, ls=":")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Ceiling")
    ax.set_ylabel("Cumulative share")
    n = S.summary_text("mavedb.rank.human.n")
    if int(n) != len(h):
        raise ValueError("C: the score sets drawn differ from the summary")
    ax.text(0.03, 0.97, f"{n} human score sets", transform=ax.transAxes, ha="left", va="top")
    d.add(panel="C", element="label", label=f"{n} human score sets",
          source=paths.name("manuscript_summaries"))


    sge_n, rep_n = S.summary_text("mavedb.rank.sge.n"), S.summary_text("mavedb.rank.replicates")
    handles = [Patch(facecolor=c_, edgecolor="none", label=l) for _, l, c_ in GROUPS]
    handles += [Line2D([], [], marker="o", ls="none", ms=5.6, mfc="none", mec="black", mew=0.8,
                       label=f"SGE score sets ({sge_n})"),
                Line2D([], [], marker="x", ls="none", ms=3.6, mec="black", mew=0.8,
                       label=f"From replicates ({rep_n})"),
                Line2D([], [], color="black", lw=1.1, label="Rank scale"),
                Line2D([], [], color=S.GREY, lw=1.1, ls=(0, (3, 2)), label="Variance scale")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.56, 0.0),
               columnspacing=1.2, handletextpad=0.4)
    # the panel letters on one line, at each grid cell's left edge
    for k, (letter, dx) in enumerate((("A", 0.115), ("B", 0.075), ("C", 0.075))):
        x0 = gs[0, k].get_position(fig).x0
        fig.text(x0 - dx, 0.955, letter, fontsize=S.FONT_LABEL, fontweight="bold", ha="left",
                 va="top")
    return fig, d


if __name__ == "__main__":
    raise SystemExit(S.main_figure(build, 6))
