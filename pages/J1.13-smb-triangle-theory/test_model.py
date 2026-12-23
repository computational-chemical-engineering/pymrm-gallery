"""Fast checks of model.py for page J1.13 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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
P14 = M.SYSTEMS["fig14"]


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_region_and_vertices():
    """Eq. 14, the vertex W and the explicit region against the implicit one on a coarse grid."""
    ref, rtol = _check("OmegaF_fig14")
    assert abs(M.omega_F(1.95, 1.0, 0.49, 0.51) / ref - 1) <= rtol
    ref, rtol = _check("vertex_fig14_Q_m3")
    assert abs(M.vertices(P14)["Q"][1] / ref - 1) <= rtol
    g = np.linspace(0.0, 1.5, 301)
    G2, G3 = np.meshgrid(g, g, indexing="ij")
    assert np.array_equal(M.implicit_inside(G2, G3, P14), M.explicit_inside(G2, G3, P14))


def test_closed_form_and_staged_route():
    """Run G: closed form against the check value, and the staged TMB at N = 100 near it, conservative."""
    m4low = -0.21 / (1490 * 0.135 / 7 * (1 - 0.21))
    pe, pr, zone = M.et_purities(0.655, 1.146, P14, 3.583, 0.409, m4low)
    ref, rtol = _check("runG_PE_ET_closed")
    assert zone == "RB" and abs(pe / ref - 1) <= rtol and pr == 100.0
    tmb = M.StagedTMB(100, P14[:3])
    s = tmb.solve((3.583, 0.655, 1.146, 0.409), P14[3:], tmb.initial(P14[3:]))
    assert abs(s["PE"] - pe) < 0.5 and s["balance"] < 1e-12


def test_closed_form_limits():
    """Beyond m3 = K_B/K_D and m2 = K_A/K_D et_purities raises; the staged product there has the feed's A to B ratio."""
    m4low = -0.21 / (1490 * 0.135 / 7 * (1 - 0.21))
    tmb = M.StagedTMB(100, P14[:3])
    for (m2, m3), key, feed in (((0.30, 0.50), "PE", 49.0), ((1.45, 1.55), "PR", 51.0)):
        with pytest.raises(ValueError):
            M.et_purities(m2, m3, P14, 3.583, 0.379, m4low)
        s = tmb.solve((3.583, m2, m3, 0.379), P14[3:], tmb.initial(P14[3:]))
        assert abs(s[key] - feed) < 1e-3
    assert M.et_zone(0.30, 0.70, P14) == "RB" and M.et_zone(1.25, 1.55, P14) == "QA"  # just within the limits


def test_stored_claim():
    """A stored claim: the closed-form purity of run C."""
    ref, _ = _check("runC_PR_ET_closed")
    assert abs(load_claims(PAGE)["c5_C_cf"] / ref - 1.0) < 1e-9
