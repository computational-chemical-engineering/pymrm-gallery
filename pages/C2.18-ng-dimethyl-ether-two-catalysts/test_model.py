"""Fast checks of model.py for page C2.18 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


@pytest.fixture(scope="module")
def law():
    """K3 of Table 1 as the root of the hydrogen constant."""
    nasa = M.keq_nasa(load_data("nasa9-dme-equilibria.csv", page=PAGE))
    return M.Law((*M.keq_graaf(), nasa[2]))


def test_state_against_check_values(law):
    """One fast solve with and without alumina against the independent rows."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name").value
    y = M.yields(M.steady(law, 0.1, phi=[0.0, 0.5], A=15.23))
    assert y[0, 0] == pytest.approx(cv["S1_only_yield"], rel=1e-9)
    assert y[1] == pytest.approx([cv["S0_yield_total"], cv["S0_yield_methanol"], cv["S0_yield_dme"]], rel=1e-9)


def test_stored_claim(law):
    """The gain at a tenth of helium, from the stored fit of the mass."""
    q = load_claims(PAGE)
    g = M.gain(law, q["A_root"], 0.1, 1.0, cox=float(M.HE10(1.0)))
    assert g["points"][0] == pytest.approx(q["he10_points_h1"], rel=1e-6)


def test_ends_of_the_range(law):
    """Finite, bounded yields at the corners of the paper's feeds and at small and large mass."""
    x, h, phi, A = (v.ravel() for v in np.meshgrid([0.01, 1.0], [1.0, 4.0], [0.0, 2.0], [0.1, 1000.0]))
    y = M.predict(law, A, x, h, phi)
    assert np.isfinite(y).all() and y.min() > -1e-9 and y[:, 0].max() < 100


def test_fit_to_run(law):
    """The mass comes back; a run near equilibrium warns; impossible inputs raise."""
    y = M.total(law, 0.3, 3.0, A=1.0)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert M.fit_to_run(law, y, 0.3, h=3.0)["A"] == pytest.approx(1.0, rel=1e-7)
    with pytest.warns(UserWarning, match="higher flow"):
        M.fit_to_run(law, 35.5, 0.5)
    for bad in (dict(measured=70.0, x=0.1), dict(measured=30.0, x=0.0), dict(measured=-1.0, x=0.1)):
        with pytest.raises(ValueError):
            M.fit_to_run(law, **bad)
    with pytest.raises(ValueError):
        M.predict(law, 15.0, 0.0)
