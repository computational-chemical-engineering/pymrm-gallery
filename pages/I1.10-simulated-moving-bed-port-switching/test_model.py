"""Fast checks of model.py for page I1.10 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _run(name):
    t = load_data("mazzotti-1997-table1.csv", page=PAGE).set_index("run").loc[name]
    return M.make_case(M.EPOXIDE, t.cT, [t[f"m{j}"] for j in (1, 2, 3, 4)])


def _check(name):
    t = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(t.value[name]), float(t.rtol[name])


def test_moving_bed_against_check_rows():
    """Run 1 at 60 tanks per section against the independent solve_bvp rows."""
    p, _ = M.Lab().bed(_run(1), 60)
    for value, name in zip(p, ("TMB_PE_run1_P60", "TMB_PR_run1_P60")):
        ref, rtol = _check(name)
        assert abs(value / ref - 1) <= rtol


def test_switched_ring_against_check_rows():
    """One fast ring: run 2, 3-3-3-3, five tanks per column; the balance closes."""
    r = M.Lab().ring(_run(2), 3, 5)
    for value, name in zip(r["P"], ("SMB_PE_run2_S3_NP5", "SMB_PR_run2_S3_NP5")):
        ref, rtol = _check(name)
        assert abs(value / ref - 1) <= rtol
    assert r["balance"] < 1e-10


def test_cost_and_cascade():
    """The designer's call returns two shares; the cascade closes its balance and matches run 2's closed raffinate."""
    lab, case = M.Lab(), _run(2)
    share = M.cost(lab, case, 3, 5)["share"]
    assert np.all((share > 90) & (share < 95))
    p = lab.stages(case, 60)
    assert abs(p[1] - M.equilibrium_purities(case)[1]) < 0.1
    assert lab.worst_balance < 1e-10


def test_stored_claim():
    """The closed raffinate purity of run 3 is the stored one."""
    assert np.isclose(M.equilibrium_purities(_run(3))[1], load_claims(PAGE)["eq_PR_run3"], rtol=1e-9)
