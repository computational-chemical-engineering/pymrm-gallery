"""Fast checks of model.py for page J4.2 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims  # noqa: E402
import model  # noqa: E402

PAGE = HERE.name
P = dict(muh=1.0, Ks=0.03, Ki=2.0, Y=0.5, theta=3.0, S0=5.0, X0=0.0, Si=10.0, Xi=0.005)


def test_closed_form_batch_time_matches_lsoda_and_stored_value():
    """The partial-fraction batch time equals an LSODA event and the stored claim."""
    t = model.t_batch(P["Xi"], 5.0, P["Si"], P)
    assert abs(t / model.batch_ivp(P["Xi"], 5.0, P["Si"], P) - 1) < 1e-9
    stored = load_claims(PAGE)["batch_time_direct_h"]
    assert abs(t - stored) <= 1e-9 * stored


def test_steady_states_and_plug_flow_solve():
    """Two nontrivial steady states with mu = 1/theta; a coarse plug-flow solve keeps S + X/Y."""
    lo, hi = model.steady_states(P)
    assert lo < np.sqrt(P["Ks"] * P["Ki"]) < hi < P["S0"]
    for s in (lo, hi):
        assert abs(float(model.mu(s, P)) * P["theta"] - 1) < 1e-12
    # a dilute feed between the two washout conditions: both roots exceed the feed
    assert model.steady_states(dict(P, S0=0.1, theta=1.3)) == []
    p = model.PlugFlowFermenter(5.0, 0.1, 3.0, P, ncell=50).solve()
    a = 5.0 + 0.1 / P["Y"]
    assert np.max(np.abs((p.c[:, 0] + p.c[:, 1] / P["Y"]) / a - 1)) < 1e-9
    assert np.allclose(p.outlet(), p.c[-1])      # outflow: the face carries the last cell


def test_fate_warns_when_no_outcome_at_tend():
    """3.49 h, 0.006 g/l, S(0) = 0, feed 5 g/l: still recovering at the default tend."""
    import warnings
    Q = dict(P, theta=3.49)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert model.fate(0.006, 0.0, 5.0, Q) == -1
    assert any(issubclass(x.category, RuntimeWarning) and "raise tend" in str(x.message)
               for x in w)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert model.fate(0.006, 0.0, 5.0, Q, tend=20000.0) == 1
    assert not w


def test_fate_recovery_from_below_does_not_warn():
    """A run that reaches the operating state from a lower substrate has an outcome."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert model.fate(2.5, 0.0, 5.0, P) == 1
