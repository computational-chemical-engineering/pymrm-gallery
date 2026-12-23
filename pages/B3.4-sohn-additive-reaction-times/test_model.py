"""Fast checks of model.py and closed_form.py for page B3.4 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import model as M  # noqa: E402
from gallery_utils import load_claims  # noqa: E402

CHECK = pd.read_csv(HERE / "data" / "check_values.csv").set_index("name")


def _rel(a, name):
    return abs(a / CHECK.loc[name, "value"] - 1.0)


def test_closed_forms_match_check_values():
    assert _rel(float(cf.f_kin(0.5, "n3")), "E_gN_n3_X0p5") < 1e-11
    assert _rel(float(cf.p_F(0.5, 3)), "E_p_F3_X0p5") < 1e-11
    assert _rel(float(cf.X_law(1.0, "n1", 1.0)), "R2_Xlaw_n1_s1_t1") < 1e-11
    assert _rel(cf.X_exact(1.0, "n1", 1.0), "R2_Xexact_n1_s1_t1") < 1e-8


def test_pellet_richardson_and_flux_identity():
    xs = []
    for n in (400, 800):
        pel = M.Pellet(n, 1.0, "n1")
        z = pel.solve(1.0)
        assert abs(pel.X_vol(z) - pel.X_flux(z, 1.0)) < 1e-11
        xs.append(pel.X_vol(z))
    assert abs(xs[1] + (xs[1] - xs[0]) / 3.0 - CHECK.loc["R2_Xexact_n1_s1_t1", "value"]) < 1e-7


def test_march_agrees_with_pellet_in_time():
    x_bvp = M.Pellet(100, 1.0, "n1").X(1.0)
    x_cn = M.March(100, 1.0, "n1").run(0.01, t_end=1.0)[1][-1]
    assert abs(x_cn - x_bvp) < 1e-6


@pytest.mark.parametrize("name", ("o2", "second", "n", "n2.5"))
def test_unknown_kinetics_raises(name):
    for f in (cf.f_kin, cf.df_kin, cf.W, cf.dW, M.d2W):
        with pytest.raises(ValueError, match="unknown solid kinetics"):
            f(0.5, name)
    with pytest.raises(ValueError, match="unknown solid kinetics"):
        cf.X_law(1.0, name, 1.0)
    with pytest.raises(ValueError, match="unknown solid kinetics"):
        M.Pellet(20, 1.0, name).X(1.0)


def test_march_kinetics_without_second_derivative_raises():
    for name in ("n2", "grain"):
        with pytest.raises(ValueError, match="unknown solid kinetics"):
            M.March(20, 1.0, name).run(0.1, t_end=0.1)


def test_stored_claim():
    stored = load_claims("B3.4-sohn-additive-reaction-times")
    assert abs(stored["R2_Xexact_n1_s1_t1"] - CHECK.loc["R2_Xexact_n1_s1_t1", "value"]) < 1e-7
