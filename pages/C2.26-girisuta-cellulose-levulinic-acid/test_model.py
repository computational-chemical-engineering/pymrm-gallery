"""Fast checks of model.py and closed_form.py for page C2.26 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import model as M  # noqa: E402
from gallery_utils import load_claims  # noqa: E402

CHECK = pd.read_csv(HERE / "data" / "check_values.csv").set_index("name")["value"]
P = cf.constants(pd.read_csv(HERE / "data" / "girisuta-2007-tables-2-4.csv", dtype=str),
                 pd.read_csv(HERE / "data" / "girisuta-2006-table2.csv", dtype=str))
C0 = 0.110
K = cf.kvec(P, 150.0, 1.0)


def _rel(a, name):
    return abs(a / CHECK[name] - 1.0)


def test_rate_constants_match_check_values():
    assert _rel(K["k1"][0], "k1C_150C_1M") < 1e-11
    assert _rel(cf.kvec(P, 200.0, 1.0)["k2"][1], "k2G_200C_1M") < 1e-11


def test_cistr_by_newton_matches_check_values():
    r = M.Cistr(K["a"], K["b"], lambda t: (K["k1"], K["k2"]), C0).solve(0.99)
    assert _rel(r["psi"], "cistr_psiLA_X99") < 1e-10 and _rel(r["tau"], "cistr_tau_min_X99") < 1e-10


def test_one_march_step_ladder():
    net = M.Network(K["a"], K["b"], lambda t: (K["k1"], K["k2"]), C0)
    tr = net.march(M.uniform_grid(100.0, 200))
    assert abs(tr.final(3) / C0 / CHECK["pfr_LA_over_C0_tau100"] - 1.0) < 1e-4      # N = 200 is second order, not converged
    assert tr.companion < 1e-13                                                     # the invariant sum is kept


def test_stored_claim():
    stored = load_claims("C2.26-girisuta-cellulose-levulinic-acid")
    assert abs(stored["a_X76"] - CHECK["cistr_X_at_psi76"]) < 1e-6
