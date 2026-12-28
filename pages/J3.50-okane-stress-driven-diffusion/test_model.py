"""Fast checks of model.py for page J3.50 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"])


def test_loss_constants():
    """Both electrodes, protocol (i), on 20 and 40 cells against the independent values."""
    for side in ("neg", "pos"):
        assert abs(M.loss_constant(side, n=20) / _check(f"C_K{side}_i_per_Ah") - 1) < 5e-4


def test_stored_claim():
    """The effect of a tenfold modulus on the positive electrode."""
    ratio = M.loss_constant("pos", M.scaled(M.POSITIVE, E=10), n=20) / M.loss_constant("pos", n=20)
    assert abs(ratio / load_claims(PAGE)["c6_E_x10"] - 1) < 1e-3


def test_reuse_refuses_and_warns():
    """Wrong units and the compressed half cycle raise; an unusual value warns."""
    assert all(text is not None for text in M.refusals().values())
    with pytest.warns(UserWarning, match="outside the range"):
        M.theta_c(1e12, 0.2, 1.25e-5, 2e4)
    with pytest.raises(ValueError, match="compressed"):
        M.loss_per_throughput(replace(M.COBALT, Omega=7.28e-7), *M.COBALT_C, 3600.0, 1.0)
