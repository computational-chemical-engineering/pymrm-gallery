"""Fast checks of model.py for page C2.22 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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
TABLE = M.parameters(load_data("todic2013-si-table-s4.csv", page=PAGE))
COND = M.conditions(load_data("todic2013-si-table-s1.csv", page=PAGE))
PRINTED = dict(table=TABLE, cond=COND)


def test_sums_against_check_values():
    """Both consumption sums at the 24 conditions against the separate script."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name")["value"]
    r = M.at_conditions(PRINTED, M.Config(), M.ALL)
    for name, col in (("rco15", r.co(15)), ("rco", r.co(M.ALL)), ("rh2", r.h2(M.ALL))):
        ref = np.array([cv[f"{name}_{i}"] for i in COND["id"]])
        assert np.abs(col / ref - 1).max() < 1e-8


def test_share_is_free_of_the_site_balance_and_a_stored_claim():
    """The share above C15 is the same for any site limit; its minimum is the stored claim."""
    a, b = (M.at_conditions(PRINTED, M.Config(), s, water=w) for s, w in ((M.ALL, 1.0), (15, 0.0)))
    share = 1 - a.co(15) / a.co(M.ALL)
    assert np.abs(share / (1 - b.co(15) / b.co(M.ALL)) - 1).max() < 1e-12
    assert share.min() == pytest.approx(load_claims(PAGE)["share_min"], rel=1e-9)


def test_pymrm_route():
    """The chain balance solved as convection along the carbon number."""
    ch = M.Kinetics(TABLE).chain(COND["T"], COND["pco"], COND["ph2"])
    T, _ = M.chain_by_pymrm(ch, 0, cells=400)
    assert np.abs(T[:M.NMAX] / ch.x[0] - 1).max() < 1e-11


def test_wrong_use_raises():
    """No default site limit, no silent answer for a wrong limit or pressure."""
    kin = M.Kinetics(TABLE)
    with pytest.raises(TypeError):
        kin.rates(493.0, 0.5, 1.0, 0.3)
    with pytest.raises(ValueError, match="positive"):
        kin.rates(493.0, 0.0, 1.0, 0.3, site_limit=15)
    with pytest.raises(ValueError, match="P_H2O"):
        kin.rates(493.0, 0.5, 1.0, -0.3, site_limit=15)
    r = kin.rates(493.0, 0.5, 1.0, 0.3, site_limit=15)
    for bad in (None, 0, 15.0, 1000):
        with pytest.raises(ValueError, match="upper limit"):
            r.co(bad)
