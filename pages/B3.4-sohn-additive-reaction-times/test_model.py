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


@pytest.mark.parametrize("F, t_cross, gap", ((1, 1.5386160, 0.0479911), (2, 1.6339000, 0.0470983)))
def test_shape_reaches_the_law(F, t_cross, gap):
    """Values of a separate shooting solution (n = 1, modulus 1)."""
    assert abs(M.crossing_P1("n1", 1.0, 200, F=F) - t_cross) < 4e-4
    assert abs(M.gap_extreme_P1("n1", 1.0, 200, F=F)[0] - gap) < 2e-5
    assert abs(M.ramp_P2(lambda t: 1.0, 1.0, 100, 0.02, F=F)["gap"] - gap) < 1e-4
    assert 0.0 < M.departure_P1("n1", 1.0, "diff", 100, F=F) < 1.0


def test_law_history_at_constant_conditions_is_the_law():
    for kin in ("n1", "n3", "grain"):
        sol = M.law_history(kin, 1.0, t_end=1.0)
        assert abs(float(sol.sol(1.0)[0]) - float(cf.X_law(1.0, kin, 1.0))) < 1e-9
    sol = M.law_history("n3", 1.0, t_end=5.0, x_stop=0.5)
    assert abs(sol.t_events[0][0] - float(cf.t_law(0.5, "n3", 1.0))) < 1e-9


def test_delay_at_low_conversion():
    """D5, n = 3: the exact delay goes to 0.4 s^2 X, the law's diffusion time to s^2 X^2 / 3."""
    X = M.Pellet(400, 1.0, "n3").X(0.03)
    assert abs((0.03 - float(cf.f_kin(X, "n3"))) / X - 0.4) < 4e-3
    assert abs(float(cf.p_F(1e-3, 3)) / 1e-6 - 1.0 / 3.0) < 1e-3


def test_history_that_starts_at_zero_raises():
    with pytest.raises(RuntimeError, match="newton failed"):
        M.March(50, 1.0, "n1", Y=lambda t: t).run(0.01, t_end=0.1)


def test_stored_claim():
    stored = load_claims("B3.4-sohn-additive-reaction-times")
    assert abs(stored["R2_Xexact_n1_s1_t1"] - CHECK.loc["R2_Xexact_n1_s1_t1", "value"]) < 1e-7
