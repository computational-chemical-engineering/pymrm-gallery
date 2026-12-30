"""Fast checks of model.py for page C2.29 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name
# atoms per molecule: CO2, CO, C3H6, H2, H2O, Ar
ATOMS = {"C": (1, 1, 3, 0, 0, 0), "H": (0, 0, 6, 2, 2, 0), "O": (2, 1, 0, 0, 1, 0)}


@pytest.mark.parametrize("element", ATOMS)
def test_elements_are_conserved(element):
    """C, H and O balances of the three reactions with C3H6 as product (n = 3 in Fig. 5)."""
    assert np.abs(np.array(ATOMS[element]) @ M.stoichiometry()).max() < 1e-14


def test_propane_needs_seven_thirds():
    """With C3H8 as product the hydrogen balance closes only for 7/3 H2 per carbon atom."""
    propane = np.array((0, 0, 8, 2, 2, 0))
    assert np.abs(propane @ M.stoichiometry(7 / 3)).max() < 1e-14
    assert np.abs(propane @ M.stoichiometry(2.0)).max() > 0.5


def test_march_against_check_rows():
    """Conversion at 21.4 g s/cm3 for the three readings against the independent check rows."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    for tag, r in (("A0", M.MICROMOL), ("A1", M.FACTOR3), ("A4", M.DISSERTATION)):
        row = cv.loc[f"{tag}_X_21.4"]
        assert abs(M.plug_flow(r, 21.4)[0, 0] / row.value - 1) <= row.rtol


def test_dispersed_bed():
    """One fast finite-volume solve: 200 and 400 cells extrapolate to the collocation result."""
    _, lim = M.dispersed_ladder(M.FACTOR3, 20.0, ns=(200, 400))
    assert np.abs(lim - M.dispersed_bvp(M.FACTOR3, 20.0)).max() < 1e-3


def test_reuse_rates():
    """``rates`` in an own balance gives the conversion of the page; wrong input raises or warns."""
    nu, feed = M.stoichiometry(), np.array(M.FEED)
    VN = M.MICROMOL.v_molar()

    def bed(T_C, m):
        def f(_, F):
            p = F / F.sum()
            return VN * nu @ np.array(M.rates(p[0], max(p[1], 0), p[3], max(p[4], 0), T_C, m,
                                              total_pressure=1.0, inlet_h2_co2=2.978))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # the multiplier 3 at 360 degC warns, by design
            s = solve_ivp(f, (0, 21.4), feed, method="Radau", rtol=1e-9, atol=1e-12)
        return 100 * (1 - s.y[0, s.t.size - 1] / feed[0])
    assert abs(bed(300, 3) - 48.966) < 1e-2
    assert abs(bed(360, 3) - 70.549) < 1e-2
    ok = dict(total_pressure=1.0, inlet_h2_co2=3.0)
    for args in ((0.2, 0.0, 0.7, 0.0, 400, 3), (0.2, 0.0, 0.7, 0.0, 299, 3), (-0.1, 0.0, 0.7, 0.0, 300, 3),
                 (0.0, 0.0, 0.7, 0.0, 300, 3), (2.4, 0.0, 7.2, 0.0, 300, 3), (0.2, 0.0, 0.7, 0.0, 300, 0)):
        with pytest.raises(ValueError):
            M.rates(*args, **ok)
    with pytest.raises(TypeError):
        M.rates(0.2, 0.0, 0.7, 0.0, 300, **ok)              # the multiplier has no default
    with pytest.warns(UserWarning):
        M.rates(0.4, 0.0, 1.2, 0.0, 300, 3, total_pressure=2.0, inlet_h2_co2=3.0)
    for T_C in (330, 360):
        with pytest.warns(UserWarning, match="300 degC only"):
            M.rates(0.24, 0.0, 0.72, 0.0, T_C, 3, **ok)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M.rates(0.24, 0.0, 0.72, 0.0, 300, 3, **ok)
        M.rates(0.24, 0.0, 0.72, 0.0, 360, 0.86, **ok)


def test_stored_claim():
    """A stored claim: the conversion of the longest bed at 360 degC with the factor 3."""
    assert abs(M.plug_flow(M.FACTOR3, 21.4, M.T360)[0, 0] / load_claims(PAGE)["X_factor3_360"] - 1) < 1e-8
