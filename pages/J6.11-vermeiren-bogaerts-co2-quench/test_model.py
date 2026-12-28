"""Fast checks of model.py for page J6.11 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


@pytest.fixture(scope="module")
def lab():
    thermo = load_data("nasa-tm4513-gas.csv", page="J6.10-snoeckx-bogaerts-plasma-co2-thermal-limit")
    rates = load_data("rate-constants.csv", page=PAGE)
    return M.Lab(list(rates.itertuples()), list(thermo[thermo.species.isin(M.SPECIES)].itertuples()))


def _check(name):
    row = load_data("check_values.csv", page=PAGE).set_index("name").loc[name]
    return float(row["value"]), float(row["rtol"])


def test_pair_ratio_of_table_s4(lab):
    """The main ratio from the set and from the reuse function, against the check row and the stored claim."""
    ref, rtol = _check("ratio_N2N5_3000")
    assert abs(lab.kinetics("S4").ratios(3000)[1, 0] / ref - 1) <= rtol
    r = M.pair_ratio(lambda T: 7.95e-18 * np.exp(-18161 / T), lambda T: 3.99e-20 * np.exp(-15275 / T), 3000.0, lab.thermo)
    assert abs(r / ref - 1) <= rtol
    assert abs(load_claims(PAGE)["c1_rho2_3000"] / ref - 1) <= 1e-3


def test_pair_ratio_refuses(lab):
    """Wrong temperature, reaction and sign stop; a unit slip warns."""
    with pytest.raises(ValueError, match="temperature"):
        M.pair_ratio(1e-18, 1e-18, 7000.0, lab.thermo)
    with pytest.raises(ValueError, match="atoms"):
        M.pair_ratio(1e-18, 1e-18, 3000.0, lab.thermo, (-1, 1, 1, 0))
    with pytest.raises(ValueError, match="positive"):
        M.pair_ratio(-1e-18, 1e-18, 3000.0, lab.thermo)
    with pytest.warns(UserWarning, match="units"):
        M.pair_ratio(1e-12, 1e-18, 3000.0, lab.thermo)


def test_parcel(lab):
    """One heated parcel against the independent route."""
    q = lab.top(M.NAMED["S4"])
    for name, key in (("Xmax", "X"), ("O", "O"), ("Tmax", "T_max"), ("Xeq", "X_eq")):
        ref, rtol = _check(f"S4_4eV_{name}")
        assert abs(q[key] / ref - 1) <= rtol


def test_core_without_reactions(lab):
    """A short ring run with all rates zero keeps the CO, the atoms and the enthalpy."""
    inert = M.Spec("S4", scale=(("1", 0.0), ("2", 0.0), ("3", 0.0)))
    q = lab.core(inert, M.CoreSpec(3e-3, m=1, steps=40))
    assert abs(q["kept"] - 1) < 1e-9 and abs(q["heat"]) < 1e-10 and q["atoms"] < 1e-10


def test_needed_cooling_refuses(lab):
    """Inputs outside the range stop before anything is solved."""
    for bad in (dict(share=1.2), dict(share=0.9, eV=8.0), dict(share=0.9, p=100.0)):
        with pytest.raises(ValueError):
            M.needed_cooling(lab, **bad)
