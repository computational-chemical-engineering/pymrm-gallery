"""Fast checks of model.py for page J3.27 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def _cell():
    thermo = M.Thermo(load_data("nist-webbook-shomate.csv", page="D3.8-degroote-froment-cpox-adiabatic-reformer"))
    volumes = load_data("fuller-1966-table1-diffusion-volumes.csv", page="A4.5-fuller-schettler-giddings")
    return M.Cell(thermo, volumes.set_index("entry").diffusion_volume.to_dict())


def _check(name):
    return float(load_data("check_values.csv", page=PAGE).set_index("name").loc[name, "value"])


def test_mechanism_closes_its_loops():
    """Five loops of Table I close; the HCO loop does not."""
    loops = M.loop_closures()
    assert abs(loops.pop("HCO") / _check("ln_hco_loop_1073") - 1) < 1e-9
    assert max(abs(v) for v in loops.values()) < 1e-3


def test_anode_against_collocation():
    """The finite-volume anode at the test gas against the stored collocation current, and its element fluxes."""
    cell = _cell()
    a = M.AnodeFV(cell, M.SurfaceMechanism(), 40).solve(M.TEST_GAS, 0.5)
    assert abs(a["i"] / _check("i_kin_test") - 1) < 1e-5
    flux = a["flux"] @ M.ELEMENTS.T * 2 * M.F * cell.ct / a["i"]
    assert np.abs(flux - [0, 0, -1]).max() < 1e-9


def test_limits_refuse_feeds_without_a_solution(monkeypatch):
    """The limiting cases raise a clear error for a feed without the species they need."""
    cell = _cell()
    cases = (("shift", [0.97, 0, 0.03, 0, 0], "carbon"), ("equilibrium", [0.97, 0, 0.03, 0, 0], "carbon"),
             ("shift", [0, 0.5, 0, 0.5, 0], "H2"), ("shift", [0.5, 0, 0, 0, 0.5], "CH4"),
             ("none", [0, 1 / 3, 2 / 3, 0, 0], "H2"))
    for mode, feed, word in cases:
        monkeypatch.setattr(M, "FEED", np.array(feed, float))
        with pytest.raises(ValueError, match=f"needs {word}"):
            M.LimitChannel(cell, M.FuelStream(cell), mode)
    with pytest.raises(ValueError, match="needs all five"):
        M.limit_anode(cell, np.array([0.97, 0, 0.03, 0, 0]), 0.5, "shift")


def test_stored_claim():
    """A stored claim: the Table I equilibrium constant of reforming relative to NIST."""
    value = np.exp(M.table_equilibrium()[0] - _cell().thermo.ln_k()[0])
    assert abs(load_claims(PAGE)["k_smr"] / value - 1) < 1e-9
