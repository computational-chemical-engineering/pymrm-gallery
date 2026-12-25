"""Fast checks of model.py for page I1.22 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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
def kin():
    return M.Kinetics(load_data("xu-froment-1989-parameters.csv", page="C2.1-xu-froment-smr"))


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_base_bed_on_30_cells(kin):
    """One bed with and one without uptake give the share of the independent code on the same grid."""
    r = M.run_accounts([M.Case()], kin, 30)[0]
    ref, rtol = _check("printed_s6_share_n30")
    assert abs(r["share"] / ref - 1) <= rtol
    assert abs(r["balance"]) < 1e-2


def test_limit_and_stored_claim():
    """The limit against the check row and against the stored claim."""
    ref, rtol = _check("ceiling_share_450C_s6")
    assert abs(M.share_limit() / ref - 1) <= rtol
    assert abs(M.share_limit() / load_claims(PAGE)["n5_limit"] - 1) < 1e-9


def test_crossing_after_an_earlier_passage_is_nan():
    """A level passed before ``after`` gives nan; a level passed later gives its time."""
    t = np.linspace(0.0, 20.0, 41)
    assert np.isnan(M.crossing(t, np.minimum(t / 2, 1.0), 0.5, after=5.0))
    assert abs(M.crossing(t, np.clip((t - 8.0) / 4, 0, 1), 0.55, after=5.0) - 10.2) < 1e-12


def test_limit_refuses_fewer_than_two_steam():
    """Complete conversion to CO2 is impossible below two H2O per CH4; two is accepted."""
    with pytest.raises(ValueError, match="two H2O"):
        M.share_limit(ratio=0.5)
    assert 0.0 < M.share_limit(ratio=2.0) < 1.0


def test_bed_still_filling_is_refused(kin):
    """A slow sorbent at ten times the feed is not full at 600 s although the outlet flow looks complete; a fast one passes."""
    kw = dict(ratio=6.0, T=723.15, P=445.7, U0=None, n=(15, 30), t_end=600.0)
    with pytest.raises(ValueError, match="not full"):
        M.bed_share(kin, 7.2, 14.8, F_CH4=10 * M.F_BASE, k=0.001, **kw)
    assert M.bed_share(kin, 7.2, 14.8, F_CH4=M.F_BASE, k=0.2, **kw)["share"] > 0


def test_wrong_use_is_refused(kin):
    """Too short an end time and bad inputs raise; a temperature outside the isotherms warns."""
    kw = dict(F_CH4=M.F_BASE, ratio=6.0, P=445.7, U0=None, k=0.2, n=(15, 30))
    with pytest.raises(ValueError, match="not full"):
        M.bed_share(kin, 7.2, 14.8, T=723.15, t_end=60.0, **kw)
    with pytest.raises(ValueError, match="positive"):
        M.bed_share(kin, 7.2, -1.0, T=723.15, **kw)
    with pytest.warns(UserWarning, match="isotherms"):
        M.share_limit(873.15)


def test_units_outside_the_paper_warn(kin):
    """A pressure in bar and a feed in mol/min warn; the base case does not."""
    kw = dict(ratio=6.0, T=723.15, U0=None, k=0.2, n=(15, 30), t_end=600.0)
    with pytest.warns(UserWarning, match="pressure"):
        try:
            M.bed_share(kin, 7.2, 14.8, F_CH4=M.F_BASE, P=4.457, **kw)
        except ValueError:                  # the bed may not be full at this pressure; the warning comes first
            pass
    with pytest.warns(UserWarning, match="methane feed"):
        M._check_feed_window(445.7, 60 * M.F_BASE)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        M._check_feed_window(445.7, M.F_BASE)
        assert M.bed_share(kin, 7.2, 14.8, F_CH4=M.F_BASE, P=445.7, **kw)["share"] > 0
