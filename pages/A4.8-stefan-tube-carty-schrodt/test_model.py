"""Fast checks of closed_form.py and model.py for page A4.8 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import model  # noqa: E402

PRINTED = pd.read_csv(HERE / "data" / "taylor-krishna-1993-printed.csv", dtype=str,
                      keep_default_na=False).set_index("item")["printed"]
CHECK = pd.read_csv(HERE / "data" / "check_values.csv").set_index("name")["value"]
PAR = cf.make_par(PRINTED)


def test_exact_flux_matches_check_value():
    """The exact matrix solution reproduces the independently computed acetone flux."""
    n = cf.ms_fluxes(PAR)
    assert abs(n[0] / CHECK["T_ms_N1"] - 1.0) < 1e-9


def test_air_profile_is_free_of_diffusivities():
    """With air stagnant the air profile is y30^(1 - eta) for any diffusivities."""
    n = cf.ms_fluxes(PAR)
    y30 = 1.0 - PAR["y0"].sum()
    for eta in (0.25, 0.5, 0.75):
        assert abs(cf.ms_profile(n, eta, PAR)[2] - y30 ** (1.0 - eta)) < 1e-11


def test_finite_volume_fluxes_match_exact_on_coarse_grid():
    """The finite-volume face fluxes agree with the exact solution within the grid error."""
    n = cf.ms_fluxes(PAR)
    tube = model.StefanTube(PAR["D"], PAR["L"], cf.c_total(PAR), PAR["y0"], PAR["yd"], n_z=40)
    nf = tube.flux(tube.solve())
    assert tube.flux_nonuniformity(tube.solve()) < 1e-10
    assert np.max(np.abs(nf[0] / n - 1.0)) < 5e-4
