"""Fast checks of model.py for page I1.11 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from pymrm.checks import check_jacobian  # noqa: E402
from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _gas():
    fuller = load_data("fuller-1966-table1-diffusion-volumes.csv", page="A4.5-fuller-schettler-giddings")
    v = fuller.set_index("entry")["diffusion_volume"]
    volumes = {"CH4": v["C"] + 4 * v["H"], **{s: v[s] for s in ("H2O", "H2", "CO", "CO2")}}
    shomate = load_data("nist-webbook-shomate.csv", page="D3.8-degroote-froment-cpox-adiabatic-reformer")
    return M.Gas(shomate, volumes)


def test_equilibrium_and_film():
    """Equilibrium at 700 C and the film gap at the test condition against the check table."""
    gas = _gas()
    check = load_data("check_values.csv", page=PAGE).set_index("name")["value"]
    assert np.allclose(gas.equilibrium(973.15), (check["eq_X_700C"], check["eq_W_700C"]), rtol=1e-6)
    assert abs(M.film_gap(gas, M.Tube(), 1700, 0.724228) / check["film_gap_1700_72.4"] - 1) < 1e-6


def test_jacobian_of_a_step():
    """Jacobian of a bare and of a coated step against central differences, with a catalyst-side drop."""
    run = M.March(_gas(), M.Tube(), M.Cases([1700, 1020], 1.6e4, drop=20.0), nr=5)
    u = np.zeros(run.layout.size)
    wave = 1 + 0.05 * np.sin(np.arange(60)).reshape(2, 5, 6)
    run.layout.view(u, "gas")[...] = np.array([0.2, 0.4, 0.3, 0.04, 0.06, 0.8]) * wave
    run.layout.view(u, "wall")[...] = [0.15, 0.35, 0.4, 0.04, 0.06, 0.85]
    run.layout.view(u, "rate")[...] = [[1.0, 0.3], [0.7, 0.2]]
    old = (run.layout.view(u, "gas") * 1.02, run.g_feed * 1.1)
    for coated in (False, True):
        assert check_jacobian(lambda x: run._step(x, old, run.cases.q, coated), u)["ok"]


def test_one_march_and_a_stored_claim():
    """One tube at the flux of the check table: conversion, gap and the enthalpy balance."""
    gas = _gas()
    check = load_data("check_values.csv", page=PAGE).set_index("name")["value"]
    run = M.March(gas, M.Tube(), M.Cases(1700, check["gas_q_1700_72.4"])).solve()
    assert abs(run.x_cup[-1, 0] - 0.724228) < 1e-3
    gap = run.t_wall[-1, 0] - gas.t_eq(run.x_cup[-1, 0])
    assert abs(gap / load_claims(PAGE)["gap_gas_72"] - 1) < 2e-3
    assert max(np.abs(b).max() for b in run.balances()) < 1e-10
