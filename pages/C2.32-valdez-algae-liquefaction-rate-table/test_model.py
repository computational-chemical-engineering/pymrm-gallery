"""Fast checks of model.py for page C2.32 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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
TAB3 = load_data("valdez2014-table3-rate-constants.csv", page=PAGE)
K = {T: TAB3[f"k_{T}"].to_numpy(dtype=float) for T in M.TEMPERATURES}
CV = load_data("check_values.csv", page=PAGE).set_index("name")


def test_batch_against_check_values():
    """C. protothecoides, 300 C, 20 min, in both row orders."""
    x0 = np.r_[86 * M.fractions((11, 53, 29, 7)), 0.88, 2.9, 0]
    for order, tag in (("component", "component"), ("printed", "labelled")):
        y = M.batch(M.network(K[300], order), x0, [20.0])[0]
        for p, v in zip(M.PRODUCTS, y):
            assert abs(v / CV.loc[f"test_{tag}_{p}", "value"] - 1) < 1e-9
        assert abs(y.sum() - x0.sum()) < 1e-9


def test_tube_against_closed_form():
    """One grid solve of the tube: first-order error at 200 cells, pure carbohydrate, Pe 1."""
    m = M.network(K[350], "component")
    exact = M.tube_exact(m, 12.0, 1.0, M.PURE[2])
    assert np.abs(M.Tube(m, 12.0, 1.0, 200).outlet(M.PURE[2]) - exact).max() < 0.05
    assert np.allclose(M.tube_exact(m, 12.0, 1e-7, M.PURE[2]), M.tube_exact(m, 12.0, 0.0, M.PURE[2]), atol=1e-4)


def test_stored_claim():
    """The bound of the printed labels at 250 C and 20 min."""
    slowest = min(-np.diag(M.network(K[250], "printed"))[:3])
    assert abs(np.exp(-20 * slowest) / load_claims(PAGE)["bound_250"] - 1) < 1e-9


def test_batch_yields_refuses_and_warns():
    """Wrong inputs raise; a time after which the composition no longer matters warns."""
    start = (80, 5, 5)
    for args in ((0.5, 0.2, 0.3, 325, 20), (0.5, 0.2, 0.2, 300, 20), (1.1, -0.1, 0.0, 300, 20),
                 (50, 20, 30, 300, 20), (0.5, 0.2, 0.3, 300, -1)):
        with pytest.raises(ValueError):
            M.batch_yields(K, *args, start)
    with pytest.raises(ValueError):
        M.batch_yields(K, 0.5, 0.2, 0.3, 300, 20, (80, 25, 5))
    with pytest.raises(ValueError, match="fractions"):
        M.batch_yields(K, 0.5, 0.2, 0.3, 300, 20, (0.8, 0.05, 0.05))
    with pytest.warns(M.CompositionFades):
        M.batch_yields(K, 0.5, 0.2, 0.3, 350, 20, start)
    with pytest.warns(M.CompositionFades):
        M.batch_yields(K, 0.5, 0.2, 0.3, 300, 20, start)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M.batch_yields(K, 0.5, 0.2, 0.3, 300, 10, start)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert M.batch_yields(K, 0.5, 0.2, 0.3, 250, 20, start)["biocrude"] > 0
