"""Fast checks of model.py for page H2.2 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
from pymrm import checks

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_printed_area():
    """Table 1 prints 226 m2 for the air case."""
    assert round(M.Air().area) == 226


def test_stage_model_and_balance():
    """100 stages at 86 % N2 and 10 % purge against the independent stage march."""
    s = M.Solver()
    out = s.outlet(0.86, 0.10)
    for name, value in (("xw_1000_86_10", out.x[M.H2O]), ("R1_10", out.recovery), ("fa_10", out.per_area)):
        ref, rtol = _check(f"f10_N100_{name}")
        assert abs(value / ref - 1) <= rtol
    assert s.imbalance < 1e-12 and s.restarts == 0


def test_plug_flow_integration():
    """The integration against the independent plug-flow row."""
    air = M.Air()
    out = M.plug_flow_ode(air, M.Solver(air).outlet(0.86, 0.10), 0.86, 0.10)
    assert abs(out.x[M.H2O] / _check("plug_xw_1000_86_10")[0] - 1) < 1e-6


def test_exact_jacobian():
    """Both fluxes: the analytic Jacobian against central differences."""
    air = M.Air()
    for scheme in ("stages", "vanleer"):
        m = M.Module(air, 12, scheme, 1000.0, 0.1)
        c = m.guess() * np.random.default_rng(1).uniform(0.8, 1.2, (12, 9))
        assert checks.check_jacobian(lambda u, m=m: m.residual(u, air.feed(0.8)), c)["ok"]


def test_stored_claim():
    """A stored claim: the dew point without purge on 100 stages."""
    dew = M.Solver().outlet(0.86).dew
    assert abs(dew / load_claims(PAGE)["dew_stages_1000_0"] - 1) < 1e-8
