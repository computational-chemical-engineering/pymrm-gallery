"""Fast checks of model.py and closed_form.py for page B3.9 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import model as M  # noqa: E402

CHECK = pd.read_csv(HERE / "data" / "check_values.csv").set_index("name")
P = cf.constants(pd.read_csv(HERE / "data" / "diblasi-2008-table1.csv", dtype=str),
                 pd.read_csv(HERE / "data" / "diblasi-2008-table2.csv", dtype=str))


def _rel(a, name):
    return abs(a / CHECK.loc[name, "value"] - 1.0)


def test_closed_forms_match_check_values():
    assert _rel(cf.selectivity(P, "99", 770.0)["C"], "R3_sC_99_TF") < 1e-10
    assert _rel(cf.T15(P, "97"), "R3_T15_97_K") < 1e-10
    y, _ = cf.heatup_paths(cf.paths(P, "99"), 10.0, P)
    assert _rel(y["C"], "T_YC_99_b10") < 1e-10


def test_level0_march_matches_numpy_check_values():
    bm = M.BatchMarch([M.one_component_block(cf.paths(P, "99"), 10.0, 300.0, 770.0),
                       M.chain_block(P["chain"]["cel"], 1.0, 300.0, 770.0)], P["R"])
    r = bm.march(64)
    assert _rel(bm.value(r["y"], 0, "C"), "V_cn_N64_YC_99_b10") < 1e-11
    assert _rel(bm.value(r["y"], 1, "char"), "V_cn_N64_char_cel_b1") < 1e-11
    assert max(r["companion"]) < 1e-12
