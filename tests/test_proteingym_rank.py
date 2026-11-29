"""ProteinGym on the rank scale (A5.2): the delivered table and summary, the bootstrap
helper on toy data, and (where the copied inputs are present) the pairing and the
table computed again."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas import paths  # noqa: E402
from atlas import proteingym_rank as pr  # noqa: E402

TSV = paths.path("proteingym_rank")
JSON = paths.path("proteingym_rank_summary")


def _delivered():
    if not TSV.exists() or not JSON.exists():
        pytest.skip("proteingym_rank_v1 not built in this checkout")
    return (pd.read_csv(TSV, sep="\t", float_precision="round_trip"),
            json.loads(JSON.read_text()))


def test_the_table_and_its_summary():
    t, js = _delivered()
    assert len(t) == 19 and list(t.columns) == pr.COLUMNS
    a = t.set_index("DMS_id")
    assert a.at["ACE2_HUMAN_Chan_2020", "urn"] == "urn:mavedb:00000069-a-1"
    assert a.at["ACE2_HUMAN_Chan_2020", "best_model"] == "MIF"
    assert a.at["BRCA1_HUMAN_Findlay_2018", "ceiling_rank"] == 0.8014739632592537
    assert (t["ceiling_rank"] > t["floor_rank"]).all()
    assert (t["n_models"] == 96).all()
    s = js["summary"]
    assert s["experiments"] == 19
    sp = s["spearman_ceiling_rank_vs_rho_best"]
    assert sp["rho"] == pytest.approx(-0.14035087719298248, abs=1e-15)
    assert (sp["resamples"], sp["seed"], sp["resamples_defined"]) == (2000, 20261129, 2000)
    assert s["experiments_rho_over_ceiling_above_1"] == 0
    assert js["pairing"]["statuses"] == {"no_match": 172, "paired": 24, "not_reproduced": 17,
                                         "ambiguous": 4}
    assert len(js["pairing"]["left_out"]) == 5
    assert js["models_dropped_for_missing_rho"] == ["Protriever"]


def test_the_bootstrap_on_toy_data():
    x = np.arange(10, dtype=float)
    a = pr.boot_spearman(x, x, seed=1, b=50)
    assert a["rho"] == pytest.approx(1.0) and a["ci_lo"] == pytest.approx(1.0)
    assert a["resamples_defined"] == 50
    b = pr.boot_spearman(x, x[::-1], seed=1, b=50)
    assert b["rho"] == pytest.approx(-1.0) and b["ci_hi"] == pytest.approx(-1.0)
    assert pr.boot_spearman(x, np.sin(x), seed=7, b=200) == pr.boot_spearman(x, np.sin(x), seed=7, b=200)


def test_computed_again_from_the_copied_inputs(tmp_path):
    if not (pr.INPUTS / "MANIFEST.json").exists():
        pytest.skip("data/raw/proteingym_v1 not present")
    _delivered()
    assert pr.main(["--out", str(tmp_path)]) == 0
    assert (tmp_path / TSV.name).read_bytes() == TSV.read_bytes()
    assert (tmp_path / JSON.name).read_bytes() == JSON.read_bytes()
