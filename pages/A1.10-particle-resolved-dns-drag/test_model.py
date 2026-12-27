"""Fast checks of closed_form.py and studies.py for page A1.10 (run with GALLERY_OFFLINE=1)."""

import sys
import warnings
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import studies as SD  # noqa: E402
from gallery_utils import load_claims  # noqa: E402

PAGE = HERE.name


def root_and_warnings(*args, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        root = SD.re_bed(*args, **kw)
    return root, [str(w.message) for w in rec]


def test_re_bed_warns_above_the_range_of_the_law():
    root, msgs = root_and_warnings(cf.f21_tang, 0.6, 8.0e5)
    assert root > SD.RE_LAW_MAX
    assert len(msgs) == 1 and "above the range of the law" in msgs[0]


def test_re_bed_is_silent_inside_the_range_and_returns_the_same_root():
    inside, msgs = root_and_warnings(cf.f21_tang, 0.3, 1.0e4)
    assert inside < SD.RE_LAW_MAX and not msgs
    over, _ = root_and_warnings(cf.f21_tang, 0.6, 8.0e5)
    for kw in (dict(re_max=None), dict(re_max=2000.0)):
        again, msgs = root_and_warnings(cf.f21_tang, 0.6, 8.0e5, **kw)
        assert again == over and not msgs


@pytest.mark.parametrize("fun, args, kw", [
    (cf.f17, (0.3, 100.0), dict(a0=0.5)), (cf.f17, (0.3, 100.0), dict(term3=2.0)), (cf.f17, (0.3, 100.0), dict(stokes_c=12.0)),
    (cf.f_ergun, (0.3, 100.0), dict(a=180.0)), (cf.f_ergun, (0.3, 100.0), dict(b=2.0)),
    (cf.f_wenyu, (0.3, 100.0), dict(beta=2.7)), (cf.f_tl, (100.0,), dict(c=1630.0))])
def test_printed_constants_are_arguments(fun, args, kw):
    assert fun(*args, **kw) != fun(*args)


def test_richardson_zaki_constants_move_the_index():
    for key, re_t in (("n_viscous", 0.1), ("c_mid", 0.5), ("e_mid", 0.5), ("c_high", 50.0), ("e_high", 50.0), ("n_turb", 1000.0)):
        moved = {**cf.RZ_CONSTS, key: cf.RZ_CONSTS[key] * 1.1}
        assert cf.n_rz(re_t, consts=moved) != cf.n_rz(re_t)


def test_stored_value():
    stored = load_claims(PAGE)["r4_n0_phi0.1"]
    assert float(cf.n0_stokes(0.1)) == pytest.approx(stored, rel=1e-2)
