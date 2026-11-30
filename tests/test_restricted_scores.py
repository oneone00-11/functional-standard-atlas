"""AlphaGenome and AlphaGenome Atlas scores are not redistributed (CONVENTIONS.md rule 7):
no table that names its variants and carries a withheld column is in the release archive's
list or in the tracked tree; the registry (atlas.predictors) holds every spelling the
repository's tables use; the public versions' records are complete; the reading rule of
atlas.paths; the packaging rule on a synthetic tree."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas import package_release as pr  # noqa: E402
from atlas import paths, predictors, public_tables  # noqa: E402


def _git_ok() -> bool:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--git-dir"],
                          capture_output=True).returncode == 0


def test_no_table_with_a_withheld_column_ships_or_is_tracked():
    if not _git_ok():
        pytest.skip("not a git checkout; the packaging list cannot be built")
    files = set(pr.manifest()) | set(pr.tracked())
    hits = [f for f in sorted(files) if (REPO / f).is_file() and pr.withheld_columns(REPO / f)]
    assert not hits, hits[:10]
    assert not [f for f in files if "_restricted" in Path(f).parts]


# names that look like the withheld columns and are not scores of them
NOT_SCORES = re.compile(r"^(rows_SPLICE_.*|nan_SPLICE_.*|.*_covered|spliceai(_walker)?_ds_ag|scored_utc)$")
LOOKS = re.compile(r"(?i)alpha_?genome|(?<![a-z])avi(?![a-z])|^(min_raw_)?SPLICE_(SITES|SITE_USAGE|JUNCTIONS)$")


def test_the_registry_holds_every_spelling_of_the_tables():
    """Every column of a table that names variants and looks like an AlphaGenome or Atlas
    score is in the registry: a new spelling cannot slip past the packaging rule."""
    if not _git_ok():
        pytest.skip("not a git checkout; the packaging list cannot be built")
    seen = {}
    for rel in pr.candidates():
        p = REPO / rel
        if p.suffix.lower() not in pr.TABLE_SUFFIXES:
            continue
        for cols in pr.headers(p):
            if predictors.names_variants(cols):
                for c in cols:
                    if LOOKS.search(str(c)) and not NOT_SCORES.match(str(c)):
                        seen.setdefault(str(c), rel)
    missing = {c: f for c, f in seen.items() if c not in predictors.RESTRICTED_COLUMNS}
    assert not missing, missing


def test_the_public_records_are_complete():
    for key, (pub_key, rec_key, _) in public_tables.TABLES.items():
        rec_path = paths.full_path(rec_key)
        if not rec_path.exists():
            pytest.skip(f"{rec_path.name} not built in this checkout")
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        pub = paths.full_path(pub_key)
        assert pub.exists()
        import hashlib
        assert rec["public"]["sha256"] == hashlib.sha256(pub.read_bytes()).hexdigest()
        cols = pd.read_parquet(pub).columns
        assert list(cols) == rec["kept_columns"] and not predictors.restricted_in(cols)
        for c, w in rec["withheld_columns"].items():
            assert c in predictors.RESTRICTED_COLUMNS
            assert set(w) == {"rows", "non_empty", "values_sha256"} and re.fullmatch(r"[0-9a-f]{64}", w["values_sha256"])
        full = paths.full_path(key)
        if full.exists():                         # where the full table is, the record matches it
            assert rec["full"]["sha256"] == hashlib.sha256(full.read_bytes()).hexdigest()
            df = pd.read_parquet(full)
            assert list(rec["withheld_columns"]) == predictors.restricted_in(df.columns)
            for c, w in rec["withheld_columns"].items():
                assert w["non_empty"] == int(df[c].notna().sum())
                assert w["values_sha256"] == public_tables.values_sha256(df[c])
        assert str(Path.home()) not in rec_path.read_text(encoding="utf-8")


def test_the_reading_rule(tmp_path):
    """The full table where it is, the public version where only that is; a withheld column
    asked of the public version fails, naming the column."""
    df = pd.DataFrame({"variant_id": ["a", "b"], "gene": ["G", "G"], "cadd": [1.5, 2.5],
                       "alphagenome": [0.1, 0.2]})
    pub = paths.full_path("score_matrix_public", tmp_path)
    df.drop(columns="alphagenome").to_parquet(pub, index=False)
    assert paths.path("score_matrix", tmp_path) == pub
    got = paths.read_parquet(paths.path("score_matrix", tmp_path))
    assert list(got["cadd"]) == [1.5, 2.5]
    with pytest.raises(paths.WithheldColumnError, match="alphagenome"):
        got["alphagenome"]
    with pytest.raises(paths.WithheldColumnError, match="alphagenome"):
        got[got["gene"] == "G"][["cadd", "alphagenome"]]
    with pytest.raises(paths.WithheldColumnError, match="make verify-public"):
        paths.read_parquet(pub, columns=["variant_id", "alphagenome"])
    full = paths.full_path("score_matrix", tmp_path)
    df.to_parquet(full, index=False)
    assert paths.path("score_matrix", tmp_path) == full
    assert type(paths.read_parquet(full)) is pd.DataFrame


def test_the_packaging_rule_on_a_synthetic_tree(tmp_path):
    """A table that names variants and carries a withheld column stays out with the records
    of its stem; a table of statistics and the public version ship; _restricted never does."""
    r = tmp_path / "results"
    (r / "_restricted").mkdir(parents=True)
    pd.DataFrame({"variant_id": ["a"], "avi": [0.5]}).to_parquet(r / "scores_v1.parquet")
    (r / "scores_v1.provenance.json").write_text("{}")
    pd.DataFrame({"variant_id": ["a"], "cadd": [1.0]}).to_parquet(r / "scores_v1_public.parquet")
    pd.DataFrame({"model": ["avi"], "AlphaGenome": [0.3]}).to_csv(r / "stats_v1.tsv", sep="\t", index=False)
    pd.DataFrame({"chrom": ["1"], "pos": [5], "ref": ["A"], "alt": ["G"],
                  "SPLICE_SITES": [0.2]}).to_csv(r / "locus_v1.csv", index=False)
    (r / "_restricted" / "raw_scores.txt").write_text("x")
    files = [p.relative_to(tmp_path).as_posix() for p in r.rglob("*") if p.is_file()
             and not pr._excluded(p.relative_to(tmp_path).as_posix())]
    out = pr.withheld(tmp_path, files)
    assert set(out) == {"results/scores_v1.parquet", "results/scores_v1.provenance.json",
                        "results/locus_v1.csv"}
    assert "results/_restricted/raw_scores.txt" not in files
