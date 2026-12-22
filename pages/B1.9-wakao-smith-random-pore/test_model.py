"""Fast checks of model.py for page B1.9 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name
T = {"t1": load_data("wakao-smith-1962-table1.csv", page=PAGE), "t2": load_data("wakao-smith-1962-table2.csv", page=PAGE)}
CV = load_data("check_values.csv", page=PAGE).set_index("name")


def test_formula_against_check_values():
    """Eq. 7 for run D1 against joints enumerated and integrated by quadrature."""
    q = M.one(M.make_runs(T["t1"], T["t2"]), "D1")
    ref = CV.loc["D1_total_Eq7"]
    assert abs(sum(M.terms(q)) / ref.value - 1) <= ref.rtol


def test_network_against_direct_solve():
    """One fast pymrm solve of the grain network, 17 grains per side."""
    for name, x in M.network_rows(M.C0, T).items():
        assert abs(x / CV.loc[name, "value"] - 1) <= CV.loc[name, "rtol"]


def test_pellet_flux():
    """The 1-D pellet on 40 cells gives Eq. 7 to 2e-5."""
    q = M.one(M.make_runs(T["t1"], T["t2"]), "A4")
    assert abs(M.Pellet(q, 40).solve() / sum(M.terms(q)) - 1) < 2e-5


def test_stored_claim():
    """A stored claim: the bulk limit of pellet D."""
    assert abs(M.study_bulk(M.C0, T)["bulk_D"] / load_claims(PAGE)["bulk_D"] - 1) < 1e-9
