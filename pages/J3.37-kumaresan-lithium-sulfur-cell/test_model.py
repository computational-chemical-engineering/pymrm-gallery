"""Fast checks of model.py for page J3.37 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_closed_forms():
    """Eq. 21 and the sulfur bound against the check rows."""
    for name, x in (("ref_U4_V", M.reference_potentials()[2]), ("bound_eps_Li2S", M.solid_bound(0.16, 1.239e-4, 2.768e-5))):
        ref, rtol = _check(name)
        assert abs(x / ref - 1) <= rtol


def test_zero_d_points():
    """One 0-D discharge: point A and the voltage dip (row z_B), and the stored claims."""
    o = M.run0(M.Case())
    for name, x in (("z_A", o.point_a()), ("z_B", o.dip()[0])):
        ref, rtol = _check(name)
        assert abs(x / ref - 1) <= rtol
    assert abs(o.point_a() / load_claims(PAGE)["c2_A"] - 1) < 1e-3
    assert abs(o.point_b()[0] / load_claims(PAGE)["c3_B"] - 1) < 1e-3


def test_one_d_start():
    """A short 1-D run conserves sulfur, lithium and charge and follows the 0-D voltage."""
    o = M.Cell1D(M.Case(), n_sep=3, n_cat=4, v_cut=2.3, tol=5e-3).solve()
    assert max(o.balances().values()) < 1e-9
    assert abs(o.at(o.volt, 0.2) - M.run0(M.Case()).state(0.2)["V"]) < 2e-3


def test_refused_inputs():
    """Impossible inputs raise."""
    with pytest.raises(ValueError):
        M.supersaturation(1.0, 1.0, 1.0, ksp_unit="g/L")
    with pytest.raises(ValueError):
        M.solid_bound(0.0, 1e-4, 1e-5)
    with pytest.raises(ValueError):  # cm3/mol
        M.solid_bound(0.16, 123.9, 27.68)
    with pytest.raises(ValueError):
        M.solid_bound(0.16, 1.239e-4, float("nan"))
    for bad in ((float("nan"), 1.0, 1.0), (1.0, float("nan"), 1.0), (1.0, 1.0, float("nan"))):
        with pytest.raises(ValueError):
            M.supersaturation(*bad)
    assert np.isclose(M.supersaturation(1000.0, 1000.0, 1.0, ksp_unit="mol/L"), 1.0)
