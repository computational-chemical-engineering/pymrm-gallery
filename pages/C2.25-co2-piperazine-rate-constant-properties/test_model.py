"""Fast checks of model.py for page C2.25 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _data():
    return {"runs": load_data("derks2006-tables3-5.csv", page=PAGE), "table": load_data("derks2006-tables6-9.csv", page=PAGE)}


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_reversible_film():
    """One film solve pair at 550 Pa against the independent collocation row."""
    s = M.load_series(*_data().values())[(25, 0.6)]
    E, _ = M.film_enhancement(373.0, s.c, s.interface(550.0), s.r, s.K)
    ref, rtol = _check("T_E_rev")
    assert abs(E / ref - 1) <= rtol


def test_conversion_keeps_the_fast_reaction_flux():
    """A converted constant gives the same flux when the ceiling is far away."""
    D, m = M.water_properties(298.15)
    k2 = M.convert_k2(5.37e4, D, m, 0.8 * D, 0.9 * m)
    a = M.absorption_flux(5.37e4, D, m, 2e-5, 9e-10, 1.0, 298.15, 0.6)
    b = M.absorption_flux(k2, 0.8 * D, 0.9 * m, 2e-5, 9e-10, 1.0, 298.15, 0.6)
    assert abs(b / a - 1) < 1e-4


def test_stored_claim():
    """The rms of the matched Bishnoi set over the seven series."""
    F = M.flux_table(M.load_series(*_data().values()))
    assert abs(M.rms_log(F["BRown"][:7]) / load_claims(PAGE)["c5_rms_BR"] - 1) < 1e-9
