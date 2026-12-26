"""Fast checks of model.py for page A4.1 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
from model import SMFilm, exact_solve, flux_ratio_iteration, method1, set_table  # noqa: E402

PAGE = HERE.name


def test_pymrm_film_against_closed_form():
    """The pymrm film at n_z = 320 reproduces the stored worst flux error against
    the closed-form solution (pymrm_vs_closed_form_reldiff_n320), rtol 1e-9."""
    base = load_data("wilke-1950-table1.csv", page=PAGE).drop_duplicates("example")
    set_table(base.set_index("example"))
    err = 0.0
    for e in base.example:
        exact = exact_solve(e)[0]
        N = SMFilm(e, n_z=320).solve()
        err = max(err, max(abs(N[i] / exact[i] - 1) for i in (0, 1)))
    stored = load_claims(PAGE)["pymrm_vs_closed_form_reldiff_n320"]
    assert abs(err - stored) <= 1e-9 * abs(stored)


def test_method1_film_whose_bracket_meets_nan():
    """A film for which the scan of eq. (14) has a bracket that ends in nan returns
    its root instead of stopping with the ValueError of brentq."""
    base = load_data("wilke-1950-table1.csv", page=PAGE).drop_duplicates("example").set_index("example")
    row = base.loc["I"].copy()
    y1, y2 = (0.261, 0.648, 0.091), (0.256, 0.649, 0.095)
    for k, n in enumerate("ABC"):
        row[f"p1_{n}"], row[f"p2_{n}"] = y1[k] * 150.0, y2[k] * 150.0
    row["D_AB"], row["D_AC"], row["D_BC"] = 2.7064, 3.4576, 0.922
    base.loc["film"] = row
    set_table(base)
    roots, _ = method1("film")
    assert len(roots) == 1


def test_flux_ratio_iteration_when_method1_has_the_wrong_sign():
    """Method 1 gives N_B the wrong sign here; the scan of the whole ratio range finds the root."""
    base = load_data("wilke-1950-table1.csv", page=PAGE).drop_duplicates("example").set_index("example")
    row = base.loc["I"].copy()
    for k, n in enumerate("ABC"):
        row[f"p1_{n}"], row[f"p2_{n}"] = (0.50, 0.32, 0.18)[k] * 150.0, (0.16, 0.58, 0.26)[k] * 150.0
    base.loc["film"] = row
    set_table(base)
    exact, (N, _) = exact_solve("film")[0], flux_ratio_iteration("film")
    assert method1("film")[0][0][1] < 0.0 < exact[1]
    assert abs(N[0] / exact[0] - 1.0) < 0.10 and abs(N[1] / exact[1] - 1.0) < 0.32
