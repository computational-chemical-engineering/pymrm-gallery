"""Fast checks of model.py for page J4.3 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims  # noqa: E402
import model  # noqa: E402

PAGE = HERE.name


def _tables():
    return model.numeric_tables(pd.read_csv(HERE / "data" / "contois1959-tables1-3.csv", dtype=str))


def test_one_culture_contois_is_monod():
    """On the line s + p = 1, eq. (12) equals eq. (11), Monod with A = b S0."""
    um, beta = model.contois_constants(0.5, 0.1)
    s = np.linspace(0.05, 1.0, 9)
    assert np.allclose(model.rate_eq12(s, 1.0 - s, um, beta), model.rate_eq11(s, 0.5, 0.1),
                       rtol=1e-14)


def test_chemostat_march_first_order_and_invariant():
    """Backward Euler against the closed form: error halves with dt; s + p = 1 kept."""
    um, beta = model.contois_constants(0.5, 0.1)
    ref = model.chemostat_time_closed(0.9, 0.606, 0.4, um, beta)
    cf = {"Rm": 0.5, "b": 0.1}
    e, inv = [], []
    for n in (200, 400):
        te, _, dev = model.chemostat_event(n, cf, 0.25, 0.40)
        e.append(abs(te / ref - 1))
        inv.append(dev)
    assert 1.8 < e[0] / e[1] < 2.2
    assert max(inv) < 1e-13


def test_pair_test_matches_stored_value():
    """The common-R_m A ratio of pair 2 reproduces the stored claim."""
    r = model.pair_test(_tables(), "2A", "2B")["A_ratio"]
    stored = load_claims(PAGE)["A_ratio_pair2"]
    assert abs(r - stored) <= 1e-9 * stored
