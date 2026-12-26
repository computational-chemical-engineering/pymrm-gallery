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


def test_friction_free_and_binary_routes_refuse_a_nonzero_top():
    """The closed forms of the friction-free and binary profiles assume zero vapour fractions at the top."""
    import pytest
    p = dict(PAR, yd=np.array([0.05, 0.20]))
    for call in (lambda: cf.nofric_fluxes(p), lambda: cf.nofric_profile(0.5, p), lambda: cf.binary_profile(0.5, p),
                 lambda: cf.route_set(p)):
        with pytest.raises(ValueError, match="zero vapour fractions at the top"):
            call()


def test_wilke_route_at_the_mean_composition():
    """Wilke diffusivities at the mean of the two end compositions, from an independent evaluation of Eq 6.1.14."""
    rs = cf.route_set(PAR)
    d = PAR["D"]
    x = 0.5 * (np.array([PAR["y0"][0], PAR["y0"][1], 1.0 - PAR["y0"].sum()]) + np.array([0.0, 0.0, 1.0]))
    dw = [(1 - x[i]) / (x[1 - i] / d[i, 1 - i] + x[2] / d[i, 2]) for i in range(2)]
    assert np.allclose(rs["wilke"]["deff"], dw, rtol=1e-12)
    n1, n2 = rs["wilke"]["N"]
    assert abs(n1 / 1.4277e-3 - 1.0) < 1e-4 and abs(n2 / 2.5942e-3 - 1.0) < 1e-4
    assert rs["wilke_interface"]["N"][0] < n1


def test_profile_aug_checks_that_the_fluxes_belong_to_its_friction():
    """For the top composition (0.05, 0.20), friction-free fluxes need inv12=0.0 in ms_profile_aug too."""
    import pytest
    p = dict(PAR, yd=np.array([0.05, 0.20]))
    n = cf.ms_fluxes(p, inv12=0.0, form="e6")
    with pytest.raises(ValueError, match="inv12"):
        cf.ms_profile_aug(n, 0.5, p)
    assert np.allclose(cf.ms_profile_aug(n, 1.0, p, inv12=0.0)[:2], p["yd"], atol=1e-9)
