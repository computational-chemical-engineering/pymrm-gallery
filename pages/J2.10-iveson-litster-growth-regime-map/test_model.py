"""Fast checks of model.py for page J2.10 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name
GOOD = dict(rpm=30, diameter=0.30, eps_wet_tapped=0.367, binder_content=0.466, rho_s=2450, rho_l=997, yield_stress=39.5e3)


def _tables():
    names = [f"iveson1998-fig{k}.csv" for k in (5, 6, 7, 8)] + ["iveson1998a-fig10.csv", "iveson2001-fig13.csv"]
    return M.Tables(*[load_data(n, page=PAGE) for n in names])


def test_check_table():
    """Every row of the independent check table."""
    cv = load_data("check_values.csv", page=PAGE)
    got = M.check_rows(_tables())
    for r in cv.itertuples():
        assert abs(got[r.name] / r.value - 1) <= r.rtol, r.name


def test_place_on_map():
    """31 um glass with water at 0.466 against the check rows; De / St_def = 8 at equal density."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name").value
    out = M.place_on_map(**GOOD)
    assert abs(out["map_1998"]["s"] / cv["s_31um_w_0.466"] - 1) < 1e-9
    assert abs(out["map_1998"]["De"] / cv["De_31um_w_0.466"] - 1) < 1e-9
    assert abs(out["map_1998"]["De"] / out["map_2001"]["St_def"] - 8) < 1e-9


@pytest.mark.parametrize("bad", [dict(eps_wet_tapped=36.7), dict(yield_stress=39.5), dict(rho_s=2.45), dict(diameter=30), dict(rpm=0)])
def test_wrong_units_are_refused(bad):
    """A value in another unit raises instead of returning a point on the map."""
    with pytest.raises(ValueError):
        M.place_on_map(**{**GOOD, **bad})


def test_stored_claim():
    """The study reproduces a stored claim."""
    assert abs(M.study(_tables())["De_60g_high"] / load_claims(PAGE)["De_60g_high"] - 1) < 1e-9


def test_place_without_wet_tapped_porosity():
    """Without the tapped porosity the saturation of 1998 is None and the density is that of the granules."""
    out = M.place_on_map(**{**GOOD, "eps_wet_tapped": None}, eps_granule=0.367)
    ref = M.place_on_map(**GOOD)
    assert out["map_1998"]["s"] is None and out["map_2001"]["s"] is not None
    assert abs(out["map_1998"]["De"] / ref["map_1998"]["De"] - 1) < 1e-12
    with pytest.raises(ValueError):
        M.place_on_map(**{**GOOD, "eps_wet_tapped": None})
