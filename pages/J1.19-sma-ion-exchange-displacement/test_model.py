"""Fast checks of model.py for page J1.19 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name
CFG = M.Config()


def test_closed_form_against_check_rows():
    """Eqs. 30, 40 and 41 against the independent check values; the second route agrees."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name").value
    a = M.closed_form(CFG)
    assert abs(a["delta"] / cv["delta"] - 1) < 1e-11
    for i, n in enumerate(M.NAMES):
        assert abs(a["C"][i] / cv[f"Cstar_{n}"] - 1) < 1e-11
        assert abs(a["salt"][i] / cv[f"C1star_{n}"] - 1) < 1e-11
    assert max(M.route_gaps(a, M.route_b(CFG)).values()) < 1e-11


def test_column_reaches_the_train():
    """One fast march: 100 cells give both plateaus to 1e-3 and close the balances."""
    a, res = M.closed_form(CFG), M.SMAColumn(CFG, 100).solve()
    t = M.read_train(res, a)
    for i, n in enumerate(M.NAMES):
        assert abs(t[n]["C"] / a["C"][i] - 1) < 1e-3
    assert np.abs(res["balance"]).max() < 1e-10


def test_weak_protein_is_not_displaced():
    """The test for displacement fails for weak binding, whatever the sign of Eq. 41."""
    for f, ok in ((1.0, True), (0.05, False), (1e-5, False)):
        c = replace(M.REUSE, K=(f * M.REUSE.K[0], *M.REUSE.K[1:]))
        assert M.displaced(c, M.closed_form(c)["delta"])[0] == ok


def test_stored_claim():
    """A stored claim: the excess of the first plateau at frozen salt."""
    assert abs(M.study_closed(CFG)["c3_excess_chy"] / load_claims(PAGE)["c3_excess_chy"] - 1) < 1e-8
