"""Fast checks of model.py and closed_form.py for page J5.1 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import model as D  # noqa: E402

CHECK = pd.read_csv(HERE / "data" / "check_values.csv").set_index("name")
TC = dict(nu0=1000.0, kap=1.0, Cm=1e-4, Cs=1e-4, q=0.5)
B0 = dict(nu0=1000.0, kap=2.0, Cm=0.0, Cs=0.0, q=0.0)


def _rel(a, name):
    return abs(a / CHECK.loc[name, "value"] - 1.0)


def test_instantaneous_averages_match_check_values():
    for tag, beta in (("beta0", 0.0), ("beta05", 0.5), ("beta1", 1.0)):
        assert _rel(cf.pdi_inst(0.999, beta), f"inst_dead_pdi_{tag}") < 1e-11
    lim, slope = cf.lch_limit_and_slope(0.5)
    assert abs(lim - 1.875) < 1e-11 and abs(slope + 2.0) < 1e-10


def test_moment_route_matches_check_values_and_distribution():
    m = D.moments(TC, 2.0, n=512)
    assert _rel(m["pdi"], "tc_pdi") < 1e-9
    d = D.distribution(TC, 2.0, n_t=512, N=5000)["at"][5000]["L"]
    assert np.max(np.abs(d / np.array([m["L0"], m["L1"], m["L2"]]) - 1.0)) < 1e-12


def test_frozen_batch_is_eq_208_209():
    m = D.moments(B0, 2.0, n=64, frozen=True)
    assert _rel(m["pdi"], "b0_frozen_pdi") < 1e-11


def test_stored_claim_is_loadable():
    from gallery_utils import load_claims
    stored = load_claims("J5.1-ray-free-radical-moments")
    assert stored["verdict_band"] == "BAND HOLDS" and stored["verdict_drift"] == "DRIFT LIFTS"
    assert abs(stored["r4_b0_pdi"] / CHECK.loc["b0_pdi", "value"] - 1.0) < 1e-9
