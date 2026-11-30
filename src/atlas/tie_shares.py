"""The share of tied scores of the splice predictors at 3-10 bp, per gene: results/tie_shares_v1.tsv.

For every SNV cell of results/matched_ceilings_v4.tsv at 3-10 bp of the three splice
predictors (SpliceAI, Pangolin, AlphaGenome), the cell's variant set is rebuilt from the full
score tables as atlas.matched_ceilings builds it, checked against the cell (the sha256 of its
sorted identifiers, set_sha, and its size, n), and its scores counted: the SNVs whose score at
least one other SNV of the cell shares exactly (n_tied) and their share (share_tied). The
derived quantities read this table (atlas.manuscript_summaries, ties.splice_3_10.*), so that
the manuscript's layer reads no score of a withheld column (CONVENTIONS.md rule 7). The table
holds counts, shares and the cells' set_sha, no score.

This module reads the AlphaGenome column and so needs the full score matrix and external genes'
table (paths.full_path); where only their public versions are, it cannot run, and its table
ships as written.

    python -m atlas.tie_shares [--out DIR]
"""
from __future__ import annotations

import argparse
import hashlib

import pandas as pd

from atlas import matched_ceilings as mc
from atlas import paths

STRATUM = "splice_3_10"
MODELS = ["spliceai_ds", "pangolin_score", "alphagenome"]
COLUMNS = ["group", "gene", "stratum", "model", "n", "n_tied", "share_tied", "set_sha"]


def table() -> pd.DataFrame:
    cells = pd.read_csv(paths.path("matched_ceilings"), sep="\t", low_memory=False)
    cells = cells[(cells["population"] == "snv") & (cells["stratum"] == STRATUM)
                  & cells["model"].isin(MODELS)]
    core = mc.load_core(paths.full_path("score_matrix"), paths.path("assay_aux"))
    ext = mc.load_external(paths.full_path("external_scores"))
    tasks = {t[0]: t[2] for t in mc.cell_tasks(pd.concat([core, ext], ignore_index=True),
                                               MODELS, [STRATUM], scopes=("snv",))}
    rows = []
    for r in cells.itertuples(index=False):
        a = tasks[(r.group, r.gene, STRATUM, r.model, "snv")]
        sha = hashlib.sha256("\n".join(sorted(a["ids"])).encode()).hexdigest()[:16]
        if sha != r.set_sha or len(a["x"]) != int(r.n):
            raise ValueError(f"tie shares: the set of {r.gene} x {r.model} is not the cell's")
        tied = pd.Series(a["x"]).duplicated(keep=False)
        rows.append({"group": r.group, "gene": r.gene, "stratum": STRATUM, "model": r.model,
                     "n": int(len(tied)), "n_tied": int(tied.sum()),
                     "share_tied": float(tied.mean()), "set_sha": sha})
    return pd.DataFrame(rows, columns=COLUMNS).sort_values(["model", "gene"], kind="stable") \
        .reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(paths.RESULTS))
    a = ap.parse_args(argv)
    t = table()
    out = paths.full_path("tie_shares", a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, sep="\t", index=False, lineterminator="\n")
    print(f"[tie_shares] {len(t)} cells -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
