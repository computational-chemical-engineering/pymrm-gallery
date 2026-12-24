"""Fast checks of model.py for page J5.7 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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
TRANSFER = M.RUNS["Transfer"]


def _check(name):
    row = load_data("check_values.csv", page=PAGE).set_index("name").loc[name]
    return float(row["value"]), float(row["rtol"])


def test_relation_hardly_moves_the_weight_average():
    """Moments without a closure and with the relation, against check rows and the stored claims."""
    free, closed = M.moments(TRANSFER), M.moments(TRANSFER, M.RELATION)
    for name, value in (("transfer_Pw", free["Pw"]), ("closure_Pw", closed["Pw"]), ("own_transfer_Pz", free["Pz"])):
        ref, rtol = _check(name)
        assert abs(value / ref - 1) <= rtol
    stored = load_claims(PAGE)
    assert abs(free["Pw"] / stored["r2_Pw_free"] - 1) < 1e-6
    assert abs((closed["Pw"] / free["Pw"] - 1) / stored["r2_shift_x1"] - 1) < 1e-2


def test_coarse_distribution():
    """One solve on the coarsest grid lies on the published ladder, 3414.1 for the weight average."""
    assert abs(M.grid(TRANSFER, 1.2).result["Pw"] / 3414.107 - 1) < 1e-6


def test_three_equations():
    """The reuse advice against the full moments for another transfer constant and combination share."""
    kin = replace(M.BASIC, kl=0.8, pair_share=0.3)
    assert abs(M.three_equations(kin) / M.moments(kin)["Pw"] - 1) < 2e-4


def test_reduced_studies_reject_other_kinetics():
    """The reduced studies have the rate ks I and a constant kt only, and say so."""
    for other in (dict(law="IM"), dict(gel="exp"), dict(alpha=0.4)):
        kin = replace(TRANSFER, **other)
        for call in (lambda: M.three_equations(kin), lambda: M.order_study(kin, 1, 0.0, 0.5),
                     lambda: M.inverse_second_moment(0.5, kin)):
            with pytest.raises(ValueError):
                call()
