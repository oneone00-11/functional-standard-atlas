"""ProteinGym on the rank scale (A5.2): the pilot's pairs, read against the rank-scale ceiling.

atlas.proteingym_pilot paired ProteinGym's substitution experiments with MaveDB deposits
and read each experiment's model correlations against the deposit's variance-scale
ceiling. This module keeps the pilot's pairing rules, by calling the pilot's own
functions, and replaces the ceiling with the rank-scale one of
results/mavedb_rank_ceilings_v1.tsv: the point estimate, only for deposits whose ceiling
exceeds its no-signal floor. The pilot's module and outputs are untouched.

Inputs
------
data/raw/proteingym_v1/  a sha256-checked copy of the pilot's downloads (CONVENTIONS.md
                         rule 6: nothing downstream reads results/_scratch/). Its
                         MANIFEST.json gives every file's URL, version and fetch date;
                         ``python -m atlas.proteingym_pilot --fetch`` downloads them again.
    pg_reference.csv, pg_spearman.csv    ProteinGym at the pilot's PG_COMMIT
    dms/                                 the DMS files of the experiments with a pairing
                                         candidate, the only ones the data check reads,
                                         extracted byte for byte from the v1.3 archive (a
                                         release archive holds no archive; the archive's
                                         url and sha256 are in MANIFEST.json, "sources")
    uniprot/                             accessions and gene names of the targets
    mavedb/, mavedb_scores/              the records of the pilot's candidate universe and
                                         the score tables of its candidates
results/mavedb_rank_ceilings_v1.tsv, results/mavedb_ceilings_v2.tsv (the status of a
deposit without a rank-scale ceiling).

The candidate universe is the pilot's: the deposits whose MaveDB records it fetched, those
of mavedb_ceilings_v1.tsv outside the protease-resistance stability platform. A deposit
of the rank-scale table outside the platform without a fetched record was never searched;
the JSON lists such deposits and the ProteinGym experiments on the same genes.

Models: ProteinGym's zero-shot models with a rho for every experiment of the table (as
the pilot: a model missing from some experiments would make the per-experiment best and
median incomparable). The best model of an experiment has the highest rho there (ties by
name).

Output
------
results/proteingym_rank_v1.tsv   one row per paired experiment with a rank-scale ceiling
                                 above its floor
results/proteingym_rank_v1.json  the definition; the pairing (the pilot's statuses); the
                                 experiments left out and why; the summary: experiments,
                                 the median and range of both ceilings, Spearman's rho of
                                 the ceiling against the best rho with a 95% percentile
                                 interval from BOOT resamples of experiments (seed SEED),
                                 rho / ceiling of the best model, and the experiments with
                                 rho / ceiling above 1

Usage (PYTHONPATH=src):
    python -m atlas.proteingym_rank                 # results/proteingym_rank_v1.*
    python -m atlas.proteingym_rank --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from atlas import paths
from atlas import proteingym_pilot as pilot

INPUTS = paths.REPO / "data" / "raw" / "proteingym_v1"
SEED = 20261129
BOOT = 2000
QUANTILES = (0.025, 0.975)
COLUMNS = ["DMS_id", "uniprot_id", "urn", "title", "method", "n_deposit", "n_proteingym",
           "ceiling_variance", "ceiling_rank", "floor_rank", "best_model", "rho_best",
           "rho_best_over_ceiling", "rho_best_over_ceiling_variance", "rho_median", "n_models"]


def _true(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


# --------------------------------------------------------------------------------------
# the pilot's loaders, reading the copy (the pilot's own read its cache)
# --------------------------------------------------------------------------------------
def load_uniprot(inputs: Path) -> pd.DataFrame:
    frames = [pd.read_csv(p, sep="\t") for p in sorted((inputs / "uniprot").glob("*.tsv"))]
    u = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["Entry", "Entry Name", "Gene Names (primary)", "Gene Names (synonym)"])
    return u.rename(columns={"Entry": "accession", "Entry Name": "entry_name",
                             "Gene Names (primary)": "gene_primary",
                             "Gene Names (synonym)": "gene_synonym"})


def load_deposits(inputs: Path) -> pd.DataFrame:
    rows = []
    for p in sorted((inputs / "mavedb").glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        acc, genes = pilot._targets(rec)
        rows.append({
            "urn": rec["urn"], "title": rec.get("title") or "",
            "description": rec.get("shortDescription") or "",
            "experiment": (rec.get("experiment") or {}).get("urn", ""),
            "accessions": sorted(acc), "genes": sorted(genes), "pubs": pilot._pubs(rec),
            "superseded_by": pilot._urn_of(rec.get("supersedingScoreSet")),
            "supersedes": pilot._urn_of(rec.get("supersededScoreSet")),
        })
    return pd.DataFrame(rows)


def scores_loader(inputs: Path):
    def load(urn: str) -> pd.DataFrame:
        path = inputs / pilot._urn_file(urn, "scores")
        if not path.exists():
            raise FileNotFoundError(path)
        return pd.read_csv(path, low_memory=False)
    return load


class _Members:
    """The extracted DMS files, read the way the pilot's DataCheck reads its archive."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def namelist(self) -> list[str]:
        return sorted(p.name for p in self.directory.glob("*.csv"))

    def read(self, name: str) -> bytes:
        return (self.directory / name).read_bytes()


class DataCheck(pilot.DataCheck):
    """The pilot's data check (its __call__ unchanged) on the extracted DMS files."""

    def __init__(self, ref: pd.DataFrame, dms: Path, scores) -> None:
        self.meta = ref.set_index("DMS_id")
        self.zip = _Members(dms)
        self.names = {n: n for n in self.zip.namelist()}
        self.scores = scores
        self._pg: dict[str, pd.DataFrame] = {}
        self._dep: dict[str, pd.DataFrame] = {}


def pairing(inputs: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The pilot's candidate table and pairing, on the copy. Returns (ref, pairs, checked)."""
    ref = pilot.load_reference(inputs / "pg_reference.csv")
    cands = pilot.candidate_table(ref, load_deposits(inputs), load_uniprot(inputs))
    absent = [u for u in sorted(set(cands["urn"]))
              if not (inputs / pilot._urn_file(u, "scores")).exists()]
    if absent:      # an unchecked candidate would decide a pair by default
        raise FileNotFoundError(f"{len(absent)} candidate score tables missing (first {absent[0]})")
    meta = ref.set_index("DMS_id")
    gone = [d for d in sorted(set(cands["DMS_id"]))
            if not (inputs / "dms" / meta.at[d, "DMS_filename"]).exists()]
    if gone:
        raise FileNotFoundError(f"{len(gone)} DMS files missing from {inputs / 'dms'} (first {gone[0]})")
    check = DataCheck(ref, inputs / "dms", scores_loader(inputs))
    pairs, checked = pilot.pair(ref, cands, check)
    return ref, pairs, checked


# --------------------------------------------------------------------------------------
def boot_spearman(x: np.ndarray, y: np.ndarray, seed: int = SEED, b: int = BOOT) -> dict:
    """Spearman's rho with a percentile interval from b resamples of the pairs; a resample
    whose rho is undefined (a constant column) is left out and counted."""
    rho = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    n = len(x)
    vals = []
    for _ in range(b):
        i = rng.integers(0, n, n)
        if np.unique(x[i]).size < 2 or np.unique(y[i]).size < 2:
            continue
        vals.append(spearmanr(x[i], y[i]).statistic)
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    lo, hi = (np.quantile(vals, QUANTILES) if len(vals) else (np.nan, np.nan))
    return {"n": int(n), "rho": rho, "ci_lo": float(lo), "ci_hi": float(hi),
            "resamples": b, "resamples_defined": int(len(vals)), "seed": seed,
            "interval": "2.5% and 97.5% quantiles of the resamples' rho"}


def _span(x: pd.Series) -> dict:
    return {"n": int(x.notna().sum()), "median": float(x.median()), "min": float(x.min()),
            "max": float(x.max())}


def build(inputs: Path = INPUTS, results: Path = paths.RESULTS) -> tuple[pd.DataFrame, dict]:
    ref, pairs, checked = pairing(inputs)
    sp = pilot.load_spearman(inputs / "pg_spearman.csv")
    models = pilot.model_columns(sp)
    rank = pd.read_csv(paths.path("mavedb_rank_ceilings", results), sep="\t", low_memory=False,
                       float_precision="round_trip")
    usable = rank[(rank["status"] == "ok") & _true(rank["reproduces_v2"]) & _true(rank["above_floor"])]
    v2 = pd.read_csv(paths.path("mavedb_ceilings", results), sep="\t", low_memory=False)

    paired = pairs[pairs["status"] == "paired"][["DMS_id", "urn"]]
    t = paired.merge(usable, on="urn", how="inner")
    left = []
    for r in paired[~paired["urn"].isin(t["urn"])].itertuples():
        if r.urn in set(rank["urn"]):
            why = "the rank-scale ceiling does not exceed its floor"
        elif r.urn in set(v2["urn"]):
            row = v2[v2["urn"] == r.urn].iloc[0]
            why = f"no rank-scale ceiling: status {row['status']} in mavedb_ceilings_v2 ({row['stratum']})"
        else:
            why = "not in mavedb_ceilings_v2"
        left.append({"DMS_id": r.DMS_id, "urn": r.urn, "reason": why})

    rho = sp.loc[t["DMS_id"], models]
    complete = [m for m in models if rho[m].notna().all()]
    dropped = sorted(set(models) - set(complete))
    rho = rho[complete]
    best = rho.apply(lambda row: row.sort_index().idxmax(), axis=1)
    meta = ref.set_index("DMS_id")
    out = pd.DataFrame({
        "DMS_id": t["DMS_id"].values,
        "uniprot_id": meta.loc[t["DMS_id"], "UniProt_ID"].values,
        "urn": t["urn"].values,
        "title": t["title"].values,
        "method": t["method"].values,
        "n_deposit": t["n"].astype(int).values,
        "n_proteingym": meta.loc[t["DMS_id"], "DMS_number_single_mutants"].astype(int).values,
        "ceiling_variance": t["ceiling_v2"].values,
        "ceiling_rank": t["ceiling_rank_own"].values,
        "floor_rank": t["floor_own"].values,
        "best_model": best.values,
        "rho_best": [rho.at[d, m] for d, m in zip(t["DMS_id"], best)],
        "rho_median": rho.median(axis=1).values,
        "n_models": len(complete),
    })
    out["rho_best_over_ceiling"] = out["rho_best"] / out["ceiling_rank"]
    out["rho_best_over_ceiling_variance"] = out["rho_best"] / out["ceiling_variance"]
    out = out[COLUMNS].sort_values("DMS_id").reset_index(drop=True)

    # deposits of the rank-scale table outside the platform that the pilot never fetched
    fetched = {p.stem for p in (inputs / "mavedb").glob("*.json")}
    unsearched = rank[(rank["stratum"] != "designed_stability")
                      & ~rank["urn"].map(lambda u: u.replace(":", "_")).isin(fetched)]
    up = load_uniprot(inputs)
    up_idx = up.set_index("entry_name") if len(up) else up
    same_gene = []
    for r in unsearched.itertuples():
        # the record is not cached: the first word of each target name stands for its symbol
        genes = {g.strip().split()[0].upper()
                 for g in str(v2.set_index("urn").at[r.urn, "target_genes"]).split(";") if g.strip()}
        for e in ref.itertuples():
            acc, pg_genes = pilot.pg_proteins(e.UniProt_ID, up_idx)
            if genes & {g.upper() for g in pg_genes}:
                same_gene.append({"urn": r.urn, "DMS_id": e.DMS_id, "first_author": e.first_author,
                                  "year": int(e.year)})

    x, y = out["ceiling_rank"].to_numpy(float), out["rho_best"].to_numpy(float)
    xv = out["ceiling_variance"].to_numpy(float)
    summ = {
        "definition": {
            "pairing": "atlas.proteingym_pilot's rules and functions (candidate_table, pair, "
                       "DataCheck) on data/raw/proteingym_v1/; its candidate universe",
            "ceiling": "mavedb_rank_ceilings_v1.tsv: ceiling_rank_own, the point estimate; "
                       "status ok, reproduces_v2 and above_floor; ceiling_variance = ceiling_v2",
            "models": f"ProteinGym's zero-shot models with a rho for every experiment of the "
                      f"table ({len(complete)} of {len(models)}); best = the highest rho of the "
                      f"experiment, ties by name",
            "rho_over_ceiling": "rho_best / ceiling_rank (and / ceiling_variance)",
            "bootstrap": {"resamples": BOOT, "seed": SEED, "unit": "experiments, with replacement",
                          "interval": "2.5% and 97.5% quantiles"},
        },
        "inputs": {"directory": "data/raw/proteingym_v1",
                   "files": len(json.loads((inputs / "MANIFEST.json").read_text())["files"])},
        "pairing": {"statuses": pairs["status"].value_counts().to_dict(),
                    "candidates_checked": int(len(checked)),
                    "paired": int(len(paired)),
                    "with_a_rank_ceiling_above_the_floor": int(len(out)),
                    "left_out": left},
        "unsearched_deposits": {
            "note": "deposits of the rank-scale table outside the platform whose MaveDB record "
                    "the pilot never fetched (they were in the platform in mavedb_ceilings_v1); "
                    "beside them, the ProteinGym experiments whose target's UniProt gene names "
                    "include the first word of the deposit's target name",
            "deposits": unsearched[["urn", "title", "stratum"]].to_dict("records"),
            "proteingym_experiments_on_the_same_genes": same_gene},
        "models_dropped_for_missing_rho": dropped,
        "summary": {
            "experiments": int(len(out)),
            "ceiling_rank": _span(out["ceiling_rank"]),
            "ceiling_variance": _span(out["ceiling_variance"]),
            "rho_best": _span(out["rho_best"]),
            "rho_best_over_ceiling": _span(out["rho_best_over_ceiling"]),
            "rho_best_over_ceiling_variance": _span(out["rho_best_over_ceiling_variance"]),
            "spearman_ceiling_rank_vs_rho_best": boot_spearman(x, y),
            "spearman_ceiling_variance_vs_rho_best": boot_spearman(xv, y),
            "experiments_rho_over_ceiling_above_1": int((out["rho_best_over_ceiling"] > 1).sum()),
            "experiments_rho_over_ceiling_variance_above_1":
                int((out["rho_best_over_ceiling_variance"] > 1).sum()),
            "best_models": out["best_model"].value_counts().to_dict(),
        },
    }
    return out, summ


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inputs", type=Path, default=INPUTS)
    ap.add_argument("--results", type=Path, default=paths.RESULTS)
    ap.add_argument("--out", type=Path, default=paths.RESULTS)
    a = ap.parse_args(argv)
    t, s = build(a.inputs, a.results)
    a.out.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out / paths.name("proteingym_rank"), sep="\t", index=False)
    (a.out / paths.name("proteingym_rank_summary")).write_text(
        json.dumps(s, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    sm = s["summary"]
    print(f"[proteingym_rank] {sm['experiments']} experiments; ceiling vs best rho "
          f"{sm['spearman_ceiling_rank_vs_rho_best']['rho']:.3f} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
