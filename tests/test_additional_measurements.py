"""The additional genes' functional measurements (atlas.additional_measurements): no
predictor column; the delivered table and its record agree with Table 1 and with each
other; built again, it gives the delivered bytes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas import additional_measurements as am  # noqa: E402
from atlas import paths, predictors  # noqa: E402


def test_no_column_is_a_predictors():
    names = set(predictors.PREDICTORS) | set(predictors.AUXILIARY) | set(predictors.EXTERNAL)
    assert not set(am.COLUMNS) & names
    assert "consequence" not in am.COLUMNS


def _delivered() -> tuple[pd.DataFrame, dict]:
    p, r = paths.path("additional_measurements"), paths.path("additional_measurements_provenance")
    if not p.exists() or not r.exists():
        pytest.skip(f"{p.name} not built in this checkout")
    return pd.read_csv(p, sep="\t", dtype=str), json.loads(r.read_text(encoding="utf-8"))


def test_the_delivered_table_and_its_record():
    t, rec = _delivered()
    assert list(t.columns) == am.COLUMNS
    assert rec["checks"]["holds"] and rec["rows"] == len(t)
    import hashlib
    assert rec["sha256"] == hashlib.sha256(paths.path("additional_measurements").read_bytes()).hexdigest()
    if paths.path("table1").exists():
        t1 = pd.read_csv(paths.path("table1"), sep="\t", dtype=str).set_index("Gene")
        got = t.groupby(["gene", "region"]).size()
        for g in am.GENES:
            for r, col in am.REGION_COLUMN.items():
                assert int(got.get((g, r), 0)) == int(t1.at[g, col].replace(",", "")), (g, r)
    # every SNV placed on GRCh38, the intronic and synonymous ones where the analysis put them
    assert int(t["variant_id"].notna().sum()) == rec["checks"]["placed"]
    assert rec["checks"]["intronic_coordinates_equal_the_analysis"]
    assert rec["checks"]["synonymous_coordinates_equal_the_analysis"]


def test_built_again_the_same_bytes(tmp_path):
    t, _ = _delivered()
    raw = Path(am.er.RAW)
    refs = paths.REPO / "data" / "refs" / "grch38_external.fa"
    if not raw.is_dir() or not paths.path("external_scores").exists() or not refs.exists():
        pytest.skip("the deposits, external_scores_v2 or data/refs/ are not in this checkout")
    assert am.main(["--out", str(tmp_path)]) == 0
    assert (tmp_path / paths.name("additional_measurements")).read_bytes() == \
        paths.path("additional_measurements").read_bytes()
