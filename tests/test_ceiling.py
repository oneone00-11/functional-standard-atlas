"""atlas.ceiling, the rank-scale ceiling of a table of scores and standard errors: the example
by the function and by the command against the values written out here (byte for byte on the
recorded platform, to verify_public's tolerance elsewhere), the same table twice giving the same
numbers; MaveDB's ceilings reproduced from their score tables with MaveDB's key (where the
tables are present); the rules on the input; another name, other seeds."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas import ceiling as ce  # noqa: E402
from atlas import paths  # noqa: E402
from atlas import rank_ceiling as rc  # noqa: E402
from atlas.verify_public import ABS_TOL, REL_TOL  # noqa: E402

EXAMPLE = REPO / "examples" / "ceiling_example.tsv"
FAST = {"bootstrap": 200, "nulls": 100}      # the README's run takes the defaults, 1,000 and 500
# the example at 200 resamples and 100 data sets without effect
PINNED = {
    "n": 397, "n_dropped": 3, "pooled_se": 0.33998800227016457, "ceiling": 0.6424822357551012,
    "ceiling_lo": 0.5894364744931802, "ceiling_hi": 0.7158950669555808,
    "floor": 0.3237240835753844, "estimable": True, "variance_scale_ceiling": 0.8516804957820023,
    "rank_reliability": 0.4127834232608734,
    "predictors": {"predictor": {"rho": 0.3044347730903746, "rho_over_ceiling": 0.47384154167714265,
                                 "rho_over_ceiling_lo": 0.3272196093153764,
                                 "rho_over_ceiling_hi": 0.5959551532147352, "note": None}},
    "bootstrap": 200, "nulls": 100, "seed": 10809105079487721428,
    "null_seed": 12307664455811480333, "name": "ceiling_example.tsv"}


def _same(got, want, where: str = "") -> None:
    """Equal: integers, booleans, text and None exactly; floats byte for byte on the recorded
    platform, elsewhere to verify_public's tolerance."""
    if isinstance(want, dict):
        assert set(got) == set(want), where
        for k in want:
            _same(got[k], want[k], f"{where}.{k}")
    elif isinstance(want, float) and not isinstance(want, bool):
        assert isinstance(got, float), where
        if paths.on_recorded_platform():
            assert got == want, (where, got, want)
        else:
            assert math.isclose(got, want, rel_tol=REL_TOL, abs_tol=ABS_TOL), (where, got, want)
    else:
        assert got == want and type(got) is type(want), (where, got, want)


def _example(**kw) -> dict:
    t = ce.read_table(EXAMPLE, "variant")
    return ce.estimate_table(t["score"], t["se"], ids=t["variant"],
                             predictors={"predictor": t["predictor"]}, **kw)


def _command(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    return subprocess.run([sys.executable, "-m", "atlas.ceiling", *args], cwd=REPO, env=env,
                          capture_output=True, text=True)


def test_the_example_by_the_function_and_by_the_command(tmp_path):
    r = _example(name="ceiling_example.tsv", **FAST)
    assert isinstance(r.pop("seconds"), float)
    _same(r, PINNED)
    out = tmp_path / "r.json"
    p = _command(str(EXAMPLE), "--id", "variant", "--predictor", "predictor", "--bootstrap", "200",
                 "--nulls", "100", "--out", str(out))
    assert p.returncode == 0, p.stderr
    assert p.stdout.startswith("ceiling_example.tsv: 397 variants counted, 3 dropped")
    rc_ = json.loads(out.read_text(encoding="utf-8"))
    assert rc_ == json.loads(p.stdout[p.stdout.index("\n{") + 1:])       # the JSON printed is the file
    rc_.pop("seconds")
    assert rc_ == r            # the same table twice: the same numbers, to the last bit


def test_the_rows_numbered_when_no_identifiers_are_given():
    t = ce.read_table(EXAMPLE, "variant")
    a = ce.estimate_table(t["score"], t["se"], bootstrap=2, nulls=2)
    b = ce.estimate_table(t["score"], t["se"], ids=[str(i) for i in range(1, len(t) + 1)],
                          bootstrap=2, nulls=2)
    a.pop("seconds"), b.pop("seconds")
    assert a == b and a["name"] == "table"


def test_another_name_gives_other_seeds():
    a = _example(name="ceiling_example.tsv", bootstrap=2, nulls=2)
    b = _example(name="another", bootstrap=2, nulls=2)
    assert (a["seed"], a["null_seed"]) == (PINNED["seed"], PINNED["null_seed"])
    assert a["seed"] != b["seed"] and a["null_seed"] != b["null_seed"]
    assert a["n"] == b["n"] and a["variance_scale_ceiling"] == b["variance_scale_ceiling"]


# --------------------------------------------------------------------- MaveDB's ceilings
@pytest.mark.parametrize("urn", ["urn:mavedb:00001263-a-2",      # method se, 871 variants
                                 "urn:mavedb:00001214-j-2"])     # method sd_as_se, 157 variants
def test_mavedb_ceilings_reproduced_with_their_key(urn):
    """The function with MaveDB's key and 100 data sets without effect gives the archived
    rank-scale ceiling, floor and variance-scale ceiling of the deposit (its score table read
    as atlas.mavedb_rank_ceilings reads it)."""
    from atlas import mavedb_rank_ceilings as mrc
    arch = paths.path("mavedb_rank_ceilings")
    if not arch.exists() or not paths.path("mavedb_ceilings").exists():
        pytest.skip("results/mavedb_rank_ceilings_v1.tsv or mavedb_ceilings_v2.tsv not in this checkout")
    p = mrc.table_path(urn)
    if p is None:
        pytest.skip(f"the score table of {urn} is not in this checkout (data/raw/, in the archive)")
    a = pd.read_csv(arch, sep="\t", float_precision="round_trip").set_index("urn").loc[urn]
    d = mrc.deposits().set_index("urn").loc[urn]
    x, _ = mrc.variant_set(pd.read_csv(p, low_memory=False), d["method"], d["error_column"])
    key = rc.cell_key("mavedb", urn, "deposit", "all", "own", rc.set_sha(x["id"]))
    r = ce.estimate_table(x["y"], x["se"], ids=x["id"], key=key, bootstrap=200, nulls=mrc.NULLS)
    assert (r["n"], r["n_dropped"], r["seed"], r["null_seed"]) == (int(a["n"]), 0, int(a["seed"]),
                                                                   int(a["null_seed"]))
    for mine, theirs in (("ceiling", "ceiling_rank_own"), ("floor", "floor_own"),
                         ("variance_scale_ceiling", "ceiling_variance_here"),
                         ("pooled_se", "pooled_se"), ("rank_reliability", "rank_reliability_own")):
        _same(r[mine], float(a[theirs]), mine)


# --------------------------------------------------------------------- the rules
def _table(n: int = 40, seed: int = 1) -> pd.DataFrame:
    g = np.random.default_rng(seed)
    return pd.DataFrame({"id": [f"x{i}" for i in range(n)], "score": g.normal(size=n),
                         "se": g.uniform(0.2, 0.4, n), "p": g.normal(size=n)})


def _run(t: pd.DataFrame, **kw) -> dict:
    return ce.estimate_table(t["score"], t["se"], ids=t["id"], bootstrap=2, nulls=2, **kw)


def test_rows_without_a_finite_score_or_a_standard_error_above_0_are_dropped_and_counted():
    t = _table()
    bad = pd.DataFrame({"id": ["b1", "b2", "b3", "b4", "b5", "b6"],
                        "score": [np.inf, np.nan, 0.1, 0.2, 0.3, "not a number"],
                        "se": [0.3, 0.3, 0.0, -0.1, np.nan, 0.3], "p": 0.0})
    r = _run(pd.concat([t, bad], ignore_index=True))
    assert (r["n"], r["n_dropped"]) == (40, 6)
    r0 = _run(t)
    assert (r0["ceiling"], r0["floor"], r0["seed"]) == (r["ceiling"], r["floor"], r["seed"])


def test_fewer_than_30_rows_counted_are_refused():
    t = _table(30)
    assert _run(t)["n"] == 30
    t.loc[0, "se"] = 0.0
    with pytest.raises(ce.TableError, match="29 rows .* at least 30"):
        _run(t)


def test_an_identifier_twice_among_the_rows_counted_is_refused():
    t = _table()
    t.loc[5, "id"] = t.loc[4, "id"]
    with pytest.raises(ce.TableError, match="more than once"):
        _run(t)
    t.loc[5, "se"] = np.nan                           # a row dropped: no longer counted
    assert _run(t)["n"] == 39


def test_a_predictor_without_a_value_on_a_row_counted_is_refused():
    t = _table()
    assert _run(t, predictors={"p": t["p"]})["predictors"]["p"]["rho"] is not None
    t.loc[3, "p"] = np.nan
    with pytest.raises(ce.TableError, match="no value on 1 of the 40 rows counted; restrict"):
        _run(t, predictors={"p": t["p"]})


def test_no_rho_over_the_ceiling_where_the_ceiling_is_not_estimable():
    t = _table(60)
    t["score"] = t["se"] * np.random.default_rng(2).normal(size=len(t))    # errors and no effect
    r = ce.estimate_table(t["score"], t["se"], ids=t["id"], predictors={"p": t["p"]},
                          bootstrap=20, nulls=20)
    assert r["estimable"] is False
    e = r["predictors"]["p"]
    assert e["rho"] is not None and e["rho_over_ceiling"] is None
    assert e["rho_over_ceiling_lo"] is None and "not estimable" in e["note"]


def test_the_command_refuses_with_a_reason(tmp_path):
    f = tmp_path / "t.csv"
    _table(20).to_csv(f, index=False)
    p = _command(str(f), "--id", "id")
    assert p.returncode == 1 and "at least 30" in p.stderr and p.stdout == ""
    p = _command(str(f), "--score", "y")
    assert p.returncode == 1 and "no column y" in p.stderr
