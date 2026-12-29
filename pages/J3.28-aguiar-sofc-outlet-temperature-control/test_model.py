"""Fast checks of model.py for page J3.28 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


@pytest.fixture(scope="module")
def run():
    """Steady states with a cache, on the NIST data of page D3.8."""
    return M.Runner(M.Thermo(load_data("nist-webbook-shomate.csv", page="D3.8-degroote-froment-cpox-adiabatic-reformer")))


def test_held_state_and_loop(run):
    """The held state at 0.2 A/cm2 and the growing loop against the independent check rows."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    cfg = M.at_load(M.BASE, 0.2)
    v = run.value(cfg, 1123.0)
    ctrl = M.reference_controller(run.th, cfg)
    w = M.richardson(*[M.Linear(run.state(cfg, n, 1123.0)).loop_eigenvalue(ctrl) for n in (100, 200)])
    for x, name in ((v["U"], "S02_U"), (v["lam"], "S02_lam"), (v["grad"], "S02_grad"), (w.real, "S02_loop_ref_re")):
        assert abs(x / cv.value[name] - 1) <= cv.rtol[name]


def test_closed_balance_closes(run):
    """With the closed balance the enthalpy of the gases equals the electric power."""
    cfg = replace(M.at_load(M.OWN, 0.2), scheme="box")
    assert abs(M.enthalpy_gap(run.state(cfg, 100, 1123.0))) < 1e-4


def test_wrong_units_are_refused(run):
    """Loads in A/cm2, lengths in cm, percentages and a set-point below the inlet raise."""
    for bad in (dict(j_mean=0.2), dict(L=40.0), dict(use=75.0), dict(upstream=10.0), dict(air=0.9), dict(P=101325.0), dict(h=1.0)):
        with pytest.raises(ValueError):
            M.reuse_steady(run, replace(M.OWN, **bad))
    with pytest.raises(ValueError, match="set-point"):
        M.reuse_steady(run, M.OWN, 1000.0)


def test_stored_claim(run):
    """A stored claim: the voltage given up at 0.2 A/cm2."""
    assert abs(M.study_message(run, M.Options())["c5_loss"] / load_claims(PAGE)["c5_loss"] - 1) < 1e-4


def test_variants_of_the_page_are_not_refused():
    """Every variant that R4 computes passes the input check of the reuse functions."""
    variants = [c for v in M.R4_PATHS.values() for c in v] + [dict(upstream=u) for u in M.R4_UPSTREAM] + list(M.R4_OTHER.values())
    for load in (1000.0, 2000.0, 3000.0, 7000.0):
        for c in variants:
            M.check_inputs(replace(M.OWN, j_mean=load, **c))
    M.check_inputs(replace(M.OWN, conduct=0.5))
