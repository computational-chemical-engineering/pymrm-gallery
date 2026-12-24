"""Fast checks of model.py for page J7.1 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_demands_at_the_test_state():
    """Steam and nitrogen, batch and limit, against the independent check rows."""
    q = M.demands(M.Cycle(), 3.0)
    for key, row in (("printed", "steam_printed"), ("drawn", "steam_drawn"), ("limit", "steam_ct"),
                     ("n2", "N2_batch"), ("n2_limit", "N2_ct")):
        ref, rtol = _check(row + "_x3.0")
        assert abs(q[key] / ref - 1) <= rtol


def test_other_carrier():
    """Carriers with a closed form: oxygen ratio as a power of delta, and net fuel linear in delta."""
    m = 4.0
    ratio = M.sweep_batch(lambda d: 1e-9 * d**-m, 1e-9, 0.02) / M.sweep_limit(lambda d: 1e-9 * d**-m, 1e-9, 0.02)[0]
    assert abs(ratio / (1 + 1 / m) ** m - 1) < 1e-9
    y = lambda d: 3 * (d - 0.001)   # noqa: E731
    assert abs(M.steam_batch(y, 0.03, 0.002) / (np.log(29) / 3) - 1) < 1e-12
    assert abs(M.steam_limit(y, 0.03, 0.002)[0] / (0.028 / 0.087) - 1) < 1e-12


def test_inputs_on_the_other_side_raise():
    """A state that no finite amount of gas reaches, or swapped states, raise."""
    with pytest.raises(ValueError, match="lose vacancies"):
        M.steam_batch(lambda d: d, 0.01, 0.02)
    with pytest.raises(ValueError, match="no finite amount"):
        M.steam_limit(lambda d: d - 0.005, 0.02, 0.004)
    with pytest.raises(ValueError, match="out of reach"):
        M.sweep_limit(lambda d: 1e-9 * d**-4.0, 0.001, 0.02, feed=1.0)


def test_one_cell_is_the_batch():
    """One stirred cell of the pymrm bed needs the steam of the batch integral."""
    c = M.Cycle()
    b = M.TwoSteps(c, M.T15, M.T10, 3)
    n = M.richardson(*(b.run("steam", 1, k)[0] for k in (100, 200)))
    assert abs(n / c.oxidiser(M.T15, M.T10, b.end, b.rd) - 1) < 5e-5


def test_few_time_steps_raise():
    """1500 C, a swing of 640 C, 1e-5 bar, 40 cells: 200 steps raise, 400 steps give the demand."""
    b = M.TwoSteps(M.Cycle(), M.T15, M.T15 - 640.0, 5)
    with pytest.raises(RuntimeError, match="newton stopped"):
        b.run("steam", 40, 200)
    assert 1.0 < b.run("steam", 40, 400)[0] / b.limit("steam") < 1.01


def test_stored_claim():
    """A stored claim: steam of the printed over the drawn form at 0.1 bar."""
    q = M.demands(M.Cycle(), 1.0)
    assert abs(q["printed"] / q["drawn"] / load_claims(PAGE)["c6_most"] - 1) < 1e-9
