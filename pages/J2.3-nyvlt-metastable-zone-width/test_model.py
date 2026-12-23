"""Fast checks of model.py and closed_form.py for page J2.3 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import model as M  # noqa: E402

CHECK = pd.read_csv(HERE / "data" / "check_values.csv").set_index("name")


def _rel(a, name):
    return abs(a / CHECK.loc[name, "value"] - 1.0)


def test_closed_forms_match_check_values():
    dts, slope, _ = cf.r1_closure()
    assert _rel(dts[1], "R1_DtN_b5_K") < 1e-10
    assert abs(slope - 4.0) < 1e-12
    pi4, us, ns = cf.bound_pi(4.0)
    assert _rel(pi4, "R2_bound_Pi_m4") < 1e-9 and _rel(ns, "R2_bound_nstar_m4") < 1e-9
    d, _ = cf.count_delta(1e-2, route="elementary")
    assert _rel(d, "R2_delta_n1e-2") < 1e-9


def test_level0_march_matches_numpy_check_values():
    r = M.march_event(0.0, "count", 0.02, 1e-2)
    assert _rel(r["s"], "V_cn_count_n1e-2_h0.02") < 1e-9
    r = M.march_event(1.0, "peak", 0.04)
    assert _rel(r["s"], "V_cn_peak_g1_h0.04") < 1e-9


def test_richardson_peak_matches_check_value_and_invariant():
    r = M.event_richardson(1.0, "peak", 0.04)
    assert _rel(r["s"], "R3_delta_p_gref1") < 1e-8
    assert r["companion"] < 1e-11 and r["n_u_ge_1"] == 0


def test_unknown_detection_rule_raises():
    with pytest.raises(ValueError, match="unknown detection rule"):
        M.march_event(1.0, "mass", 0.04, 0.01)
    with pytest.raises(ValueError, match="unknown detection rule"):
        cf.ode_event(1.0, "mass", 0.1)


def test_other_orders_match_radau():
    r = M.event_richardson(1.0, "peak", 0.04, ph=dict(m=6, g=2))
    assert abs(r["s"] / cf.ode_event(1.0, "peak", m=6.0, g=2.0)[0] - 1.0) < 1e-7


def test_elementary_count_route_refuses_other_orders():
    with pytest.raises(ValueError, match="m = 4"):
        cf.count_integral(0.5, m=6.0, route="elementary")
