"""Fast checks of model.py for page J4.13 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_paper_grid_against_check_rows():
    """One run on the eight cells at DO 0.6 gives the independent check rows."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    o = M.solve(replace(M.PRINTED, DO=0.6), ("equal", 8))[1]
    for k in ("NH4", "NO2", "NO3", "N2", "Oc", "JO2"):
        r = cv.loc[f"cell8_DO0.6_{k}"]
        assert abs(o[k] / r.value - 1) <= r.rtol


def test_row_of_the_case_table():
    """One resolved row of film-cases.csv computed again."""
    d = load_data("film-cases.csv", page=PAGE, keep_default_na=False, na_values=[""])
    row = d[(d.study == "curve") & (d["set"] == "refitted") & (d.L_mm == 0.7) & (d.DO_g_m3 == 0.36)].iloc[0]
    assert abs(M.case_row(row.to_dict())["N2"] / row.N2 - 1) < 1e-5


def test_stored_claim():
    """A stored claim: the best oxygen level of the 0.7 mm film on the eight cells."""
    o = M.optimum(M.PRINTED, ("equal", 8), hi=2.4, xatol=2e-4)
    assert abs(o["DO"] / load_claims(PAGE)["do8_0.7_printed"] - 1) < 1e-3


def test_nitrogen_closes():
    """The rows of Table AI, as read, close in nitrogen; the printed 1/1/14 does not."""
    assert M.nitrogen_closure(M.PRINTED) < 1e-12
    assert M.nitrogen_closure(replace(M.PRINTED, no3_growth_AN=1 / 14)) > 0.5
