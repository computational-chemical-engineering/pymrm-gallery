"""Fast checks of model.py for page D3.12 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_front_and_stored_claims():
    """The fit without wall loss: constant, tail temperature and balances."""
    front = M.fit_without_wall("C5", 13.48)
    stored = load_claims(PAGE)
    assert abs(front.zeta / stored["zeta_none"] - 1) < 1e-4
    assert abs(front.behind(0.145) / stored["T145_none"] - 1) < 1e-4
    assert max(front.balances().values()) < 1e-9


def test_enthalpy_against_handbook():
    """Enthalpy of CO2 and N2 between 298 K and 1000 K (33.4 and 21.5 kJ/mol)."""
    for name, ref in (("CO2", 33.40e3), ("N2", 21.46e3)):
        assert abs(M.enthalpy(name, 1000.0) - M.enthalpy(name, 298.15) - ref) < 50


def test_hand_balance():
    """The hand balance against a check row, and its refusals."""
    row = load_data("tinaut-2008-fig6-fig7-fig8.csv", page=PAGE).set_index("condition").loc["C5"]
    ref = load_data("check_values.csv", page=PAGE).set_index("name").value["bal_left_share_C5"]
    value = M.heat_left(row.mair_exp_kg_m2_s, row.mbms_exp_kg_m2_s, row.Tmax_exp_K)
    assert abs(value / ref - 1) < 1e-6
    for bad in ((-0.1, 0.04, 1100.0), (0.1, 0.04, 400.0), (0.2, 0.02, 1100.0)):
        with pytest.raises(ValueError):
            M.heat_left(*bad)


def test_unknown_particle_size_and_tube_constant():
    """A particle size without a bulk density raises a clear error; the tube diameter is a named constant."""
    with pytest.raises(ValueError, match="RHO_BULK"):
        M.BarkFront(6, 0.1, 0.1)
    assert M.BarkFront.diameter == M.TUBE_DIAMETER == 0.05


def test_diameter_is_read_when_a_front_is_made():
    """`BarkFront.diameter` sets the wall area per bed volume of a front made after it is set; `TUBE_DIAMETER` is only its value at import."""
    old = M.BarkFront.diameter
    narrow = M.BarkFront(*M.CONDITIONS["C5"], 0.29, 18.0).solve()
    try:
        M.BarkFront.diameter = 0.10
        wide = M.BarkFront(*M.CONDITIONS["C5"], 0.29, 18.0).solve()
        M.TUBE_DIAMETER = 0.02                          # no effect on a front made now
        again = M.BarkFront(*M.CONDITIONS["C5"], 0.29, 18.0).solve()
    finally:
        M.BarkFront.diameter = old
        M.TUBE_DIAMETER = 0.05
    assert narrow.converged and wide.converged and again.converged
    assert abs(wide.speed / narrow.speed - 1) > 0.05
    assert abs(again.speed / wide.speed - 1) < 1e-9
    assert M.BarkFront.diameter == old == 0.05
