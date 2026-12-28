"""Fast checks of model.py for page J1.20 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


@pytest.fixture(scope="module")
def lab():
    names = ("table1", "table2", "fig4a-n2", "fig6-n2", "fig7", "fig5a-half")
    return M.Lab(*(load_data(f"wilkins2019-{n}.csv", page=PAGE) for n in names))


@pytest.fixture(scope="module")
def record(lab):
    """One fast solve: run 1 on 20 cells and 200 steps."""
    col, h = lab.solve([lab.case(0)], n=20, steps=200)
    return col, h


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"])


def test_column_against_check_values(record):
    col, h = record
    assert abs(h["area"][0] / 0.45 / _check("col_area_1") - 1) < 3e-3
    assert abs(col.kappa(h)[0] / _check("col_kappa_1") - 1) < 1e-2
    assert abs(h["content"][0] - h["content0"][0] + h["n2_out"][0]) < 1e-10


def _sweep(h, lag_s=0.0, late=0.0, **kw):
    per_bed = M.V_VOID / (50e-6 / 60)
    t = h["tbar"]
    y1, y2 = (np.interp(t - late, t, h[k][:, 0]) for k in ("y1", "y2"))
    arg = dict(y_strong0=0.05, y_weak0=0.45, sweep_ccm=50.0, void_m3=M.V_VOID, mass_kg=0.02302, T_C=24.4, P_bar=0.95,
               pore_ratio=0.0)
    arg.update(kw)
    return M.helium_sweep_loading(t * per_bed, y1, y2, lag_s=lag_s, **arg)


def test_helium_sweep_returns_the_known_loading(lab, record):
    col, h = record
    true = lab.equilibrium(0)
    out = _sweep(h, kappa=float(col.kappa(h)[0]))
    assert out["low"] < true < out["high"]
    assert abs(out["value"] / true - 1) < 2e-3
    late = _sweep(h, kappa=float(col.kappa(h)[0]), late=0.3, lag_s=0.3 * M.V_VOID / (50e-6 / 60))
    assert abs(late["value"] / true - 1) < 5e-3


def test_gas_in_the_pores_counts(lab):
    """A bed with gas in the pores: the loading with the N2 in the pores comes back, and not without pore_ratio."""
    col, h = lab.solve([lab.case(0, pore_ratio=M.PORE_RATIO)], n=20, steps=200)
    true = h["q0"][0] + lab.u[0] * M.PORE_RATIO * 0.45
    kappa = float(col.kappa(h)[0])
    assert abs(_sweep(h, kappa=kappa, pore_ratio=M.PORE_RATIO)["value"] / true - 1) < 2e-3
    assert _sweep(h, kappa=kappa)["value"] / true - 1 > 0.05


def test_pore_ratio_must_be_stated():
    with pytest.raises(TypeError, match="pore_ratio"):
        M.helium_sweep_loading([0, 1, 2], [0, 0, 0], [0, 0, 0], 0.05, 0.45, 50, M.V_VOID, 0.023, 24, 0.96)


def test_refuses_wrong_units(record):
    with pytest.raises(ValueError, match="packed bed"):
        _sweep(record[1], void_m3=1e6 * M.V_VOID)
    with pytest.raises(ValueError, match="units of time"):
        _sweep(record[1], sweep_ccm=50.0 / 60)


@pytest.mark.parametrize("kw", [dict(y_strong0=0.55), dict(sweep_ccm=-50.0), dict(y_weak0=0.0), dict(kappa=3.0),
                                dict(lag_s=-1.0), dict(P_bar=0.0), dict(end_fraction=1e-9), dict(pore_ratio=-0.1)])
def test_refusals(record, kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError):
            _sweep(record[1], **kw)


def test_warning_outside_the_runs(record):
    with pytest.warns(UserWarning, match="T_C"):
        _sweep(record[1], T_C=60.0)


def test_bearable_flow_error():
    assert M.bearable_flow_error(0.1, 21.0) == pytest.approx(0.005)
    assert M.bearable_flow_error(0.1, 1.5) == pytest.approx(0.2)
    assert M.bearable_flow_error(0.1, 20.5, 2.0) == pytest.approx(0.0025)
    for bad in ((0.0, 20.0), (1.0, 20.0), (0.1, 1.0), (0.1, 20.0, 0.5), (0.1, float("nan"))):
        with pytest.raises(ValueError):
            M.bearable_flow_error(*bad)


def test_stored_claim(lab):
    """A stored claim: the flow worth of the N2 with the printed loadings."""
    assert abs(lab.flow_worth()[2].max() / load_claims(PAGE)["w_max"] - 1) < 1e-9
