"""Fast checks of model.py for page J3.23 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from pymrm.checks import check_jacobian  # noqa: E402
from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


@pytest.mark.parametrize("row", ["K01_200um_200mA_dif_co2", "K01_200um_200mA_mig_sat", "KCl_200um_200mA_mig_co2",
                                 "KOH_200um_200mA_dif_co2", "K01_200um_200mA_mig_depth_um"])
def test_check_rows(row):
    """Independent check values on the finest mesh of the ladder."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    assert abs(M.check_row(row) / cv.loc[row, "value"] - 1) <= cv.loc[row, "rtol"]


def test_second_route():
    """The collocation route at the reuse case, 0.5 M KHCO3."""
    case = M.Case(conc=500.0, delta=150e-6)
    assert M.state(case, 120.0)["co2"] == pytest.approx(M.bvp_route(case, 120.0)["co2"], rel=2e-4)


def test_jacobian():
    """Exact Jacobian with migration and with CO2 by activity, KCl in the bulk."""
    for activity in (False, True):
        layer = M.Layer(M.Case(salt="KCl", conc=1000.0, activity=activity, pore=0.465, n_cat=4, n_liq=10))
        u = np.random.default_rng(1).uniform(0.3, 1.5, layer.shape)
        assert check_jacobian(lambda v: layer.residual(v, 100.0), u)["ok"]


def test_wrong_side_raises():
    """Units and cases outside the model stop with an error."""
    for bad in (dict(delta=150.0), dict(layer=0.1), dict(conc=0.5), dict(conc=1.0), dict(conc=9.0), dict(salt="NaCl"), dict(k_local=True), dict(fe=90.0), dict(pore=46.5)):
        with pytest.raises(ValueError):
            M.Case(**bad)
    case = M.Case()
    for call in (lambda: M.state(case, -1.0), lambda: M.saturation_rule(case, -1.0), lambda: M.layer_loss(case, -1.0),
                 lambda: M.feed_depth(case, 0.0), lambda: M.feed_depth(case, 200.0, far_end=2.0),
                 lambda: M.state(replace(case, layer=1e-5)), lambda: M.saturation_rule(replace(case, salt="KOH"), 1.0),
                 lambda: M.layer_loss(replace(case, salt="KOH"), 1.0)):
        with pytest.raises(ValueError):
            call()


def test_units_limits():
    """A concentration of 10 mol/m3 (0.01 M) is the lowest accepted; a current in A/m2 is not caught."""
    M.Case(conc=10.0)
    M.check_current(2000.0)


def test_k_local_jacobian():
    """K+ from the charge balance in the solubility only: exact Jacobian."""
    layer = M.Layer(M.Case(migration=False, k_local=True, n_cat=4, n_liq=10))
    u = np.random.default_rng(2).uniform(0.3, 1.5, layer.shape)
    assert check_jacobian(lambda v: layer.residual(v, 100.0), u)["ok"]


def test_stored_claim():
    """A stored claim: the loss inside the catalyst layer at the test condition."""
    s = M.state(M.Case(migration=False))
    assert s["sat"] - s["co2"] == pytest.approx(load_claims(PAGE)["drop_p"], rel=1e-6)
