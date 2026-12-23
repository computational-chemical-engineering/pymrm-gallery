"""Fast checks of the D3.3 interface of page C2.4 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import model as M  # noqa: E402

CHECK = pd.read_csv(HERE / "data" / "check_values.csv").set_index("name")["value"]
PRINTED = pd.read_csv(HERE / "data" / "graaf-1988-printed.csv", dtype=str, keep_default_na=False)
TC = (499.3, 50.0, np.array([0.08, 0.10, 0.79, 0.02, 0.01]))
IC = (518.15, 50.0, np.array([0.10, 0.04, 0.82, 0.03, 0.01]))
FEED7 = np.array([0.092, 0.105, 0.803, 0.0, 0.0])


def _rates(kin, cond):
    T, p, y = cond
    return kin.rates(M.fugacities_ideal(y, p), T)


def test_typed_constants_equal_printed_strings():
    assert M.from_table(PRINTED) == M.GRAAF1988


def test_rates_at_tc_and_ic_match_check_values():
    kin = M.GraafKinetics()
    for cond, tag in ((TC, "TC"), (IC, "IC_T518.15_p50")):
        r = _rates(kin, cond)
        ref = CHECK[[f"R1_rA3_{tag}", f"R1_rB2_{tag}", f"R1_rC3_{tag}"]].to_numpy()
        assert np.allclose(r, ref, rtol=1e-10, atol=0.0)


def test_species_rates_and_signs():
    kin = M.GraafKinetics()
    T, p, y = TC
    sr = kin.species_rates(M.fugacities_ideal(y, p), T)
    ref = CHECK[[f"R1_r_{s}_TC" for s in M.SPECIES]].to_numpy()
    assert np.allclose(sr, ref, rtol=1e-10, atol=0.0)
    # the forward shift runs at both test conditions: r_B2 < 0 (reaction B as written makes CO and H2O)
    assert _rates(kin, TC)[1] < 0 and _rates(kin, IC)[1] < 0
    # 1/Kp2 in place of Kp2 (VB&F's K3*) turns r_B2 positive at TC
    inv = {"Kp3": M.EQUIL_VBF["Kp3"], "Kp2": (2073.0, -2.029)}
    assert _rates(M.GraafKinetics(eq=inv), TC)[1] > 0


def test_each_rate_vanishes_at_equilibrium():
    kin = M.GraafKinetics()
    for p in (15.0, 50.0):
        y, _ = M.equilibrium_composition(FEED7, 499.3, p, kin)
        ref = CHECK[[f"R2_yeq_{s}_feed7_T499.3_p{p:g}" for s in M.SPECIES]].to_numpy()
        assert np.allclose(y, ref, rtol=1e-9, atol=0.0)
        f = M.fugacities_ideal(y, p)
        fwd = kin.rates(np.array([f[0], f[1], f[2], 0.0, 0.0]), 499.3)
        assert np.all(np.abs(kin.rates(f, 499.3)) < 1e-9 * np.abs(fwd))
        assert np.allclose(kin.approach(f, 499.3), 1.0, rtol=1e-10, atol=0.0)


def test_equilibrium_with_an_inert_through_the_extents():
    kin = M.GraafKinetics()
    y_in = np.array([0.08, 0.08, 0.64, 0.0, 0.0])      # 20 % inert
    y5, x = M.equilibrium_composition(y_in, 500.0, 50.0, kin)
    y = (y_in + M.NU[:, :2] @ x) / (1 - 2 * x[0])
    assert np.isclose(y5.sum(), 1.0, rtol=1e-14) and y.sum() < 0.8
    assert np.allclose(kin.approach(M.fugacities_ideal(y, 50.0), 500.0), 1.0, rtol=1e-10, atol=0.0)
    assert kin.approach(M.fugacities_ideal(y5, 50.0), 500.0)[0] < 0.7     # y5 is not the composition with the inert


def test_edited_changes_one_constant_only():
    kin = M.GraafKinetics()
    k2 = kin.edited("k_C3", A=0.0)
    assert k2.par["k_C3"] == (0.0, M.GRAAF1988["k_C3"][1])
    assert kin.par == M.GRAAF1988                     # the original is untouched
    assert all(k2.par[k] == kin.par[k] for k in kin.par if k != "k_C3")
    assert _rates(k2, TC)[2] == 0.0 and _rates(k2, TC)[0] == _rates(kin, TC)[0]


def test_equilibrium_constants_and_reading_e2():
    k1, k2, k3 = M.equilibrium_constants(499.3)
    assert np.isclose(k2, CHECK["R2_Kp2_T499.3"], rtol=1e-11, atol=0.0)
    assert np.isclose(k1 * k2, k3, rtol=1e-14, atol=0.0)
    a1, a2, a3 = M.equilibrium_constants(499.3, std="atm")
    assert a2 == k2 and np.isclose(a3, k3 / 1.013 ** 2, rtol=1e-14, atol=0.0)


def test_one_basket_solve():
    sb = M.SpinningBasket(M.GraafKinetics(), FEED7, 499.3, 15.0)
    _, y, _ = sb.state(1e-3)
    assert np.isclose(y[3], CHECK["R3_yCH3OH_p15_phiW0.001"], rtol=1e-9, atol=0.0)
