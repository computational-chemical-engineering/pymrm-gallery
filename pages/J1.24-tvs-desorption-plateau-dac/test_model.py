"""Fast checks of model.py for page J1.24 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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
CHECK = load_data("check_values.csv", page=PAGE).set_index("name")


def _wall():
    w = load_data("wurzbacher2016-fig2-wall.csv", page=PAGE)
    return w.t_min.to_numpy(float), w.T_C.to_numpy(float)


@pytest.mark.parametrize("name, value", [
    ("qw0_mol_kg", lambda s: s.water(293.15, 13.5)),
    ("qc0_mol_kg", lambda s: s.co2(293.15, 13.5, 0.4)),
    ("level_62_C", lambda s: M.hand_level(M.Case()) - M.ZERO_C),
])
def test_closed_forms(name, value):
    """Loadings at the start and the hand balance against the independent check rows."""
    ref, rtol = CHECK.loc[name, "value"], CHECK.loc[name, "rtol"]
    assert abs(float(value(M.Sorbent())) / ref - 1) <= rtol


def test_short_run():
    """Eight minutes of run M3 on 5 x 5 cells: the level, and the amounts close."""
    h = M.BedModel(M.Case(), _wall(), n=5, dt=(5.0, 15.0)).run(8.0)
    assert abs(h.at("T_C", 7.0) - CHECK.loc["printed_T7_C", "value"]) < 0.1
    assert np.allclose(h.out.sum(0), h.held[0] - h.held[-1], atol=1e-8)


def test_standstill_refuses_and_warns():
    """Impossible inputs raise; a case outside the tested range warns."""
    s = M.Sorbent()
    arg = dict(p=62.0, T_load=20.0, p_w_load=13.5, water_loading=s.water, dh_w=s.dh_w, c_s=s.c_s)
    for bad in (dict(p=10.0), dict(p_w_load=30.0), dict(c_s=-1.0), dict(dh_w=-1.0), dict(T_load=293.15)):
        with pytest.raises(ValueError):
            M.standstill(**{**arg, **bad})
    with pytest.raises(ValueError, match="J/mol"):                      # kJ/mol given
        M.standstill(**{**arg, "dh_w": 49.0})
    with pytest.raises(ValueError, match="J/kg/K"):                     # kJ/kg/K given
        M.standstill(**{**arg, "c_s": 2.07})
    with pytest.warns(UserWarning, match="tested range"):
        M.standstill(**{**arg, "p": 150.0})
    with pytest.warns(UserWarning, match="tested range"):
        M.standstill(**{**arg, "T_load": 19.0})
    for factor in (0.018015, 18.015):                                   # an isotherm in kg/kg or g/kg of dry sorbent
        with pytest.warns(UserWarning, match="mol per kg"):
            M.standstill(**{**arg, "water_loading": lambda T, p, f=factor: f * s.water(T, p)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M.standstill(**arg)


def test_stored_claim():
    """The stored hand level is the one the model gives."""
    assert abs(M.hand_level(M.Case()) - M.ZERO_C - load_claims(PAGE)["c3_level"]) < 1e-6
