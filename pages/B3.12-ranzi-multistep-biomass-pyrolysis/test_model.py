"""Fast checks of model.py for page B3.12 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name
PINE = (("CELL", 41.7), ("GMSW", 13.9), ("LIGO", 0.8 * 32.6), ("LIGC", 0.2 * 32.6), ("TANN", 6.0), ("ACQUA", 5.2))


@pytest.fixture(scope="module")
def tables():
    """The typed schemes with their formulas and the added products."""
    sp = load_data("species.csv", page=PAGE)
    schemes = {k: M.scheme_from_table(load_data(f, page=PAGE))
               for k, f in (("2017", "ranzi2017-table1.csv"), ("2018", "debiagi2018-as-reprinted-ornl.csv"))}
    added = [(int(r.reaction), r.species, r.coefficient) for r in load_data("added-products.csv", page=PAGE).itertuples()]
    return M.Tables(schemes, {s: M.parse_formula(f) for s, f in zip(sp.species, sp.formula)}, dict(zip(sp.species, sp.phase)), added)


def test_balances(tables):
    """Five rows of the printed 2017 table are open; the completed table and the 2018 scheme close."""
    def still_open(reading):
        return [k for k, b in M.element_balance(tables.scheme(reading), tables.formulas).items() if not b["closes"]]
    assert still_open(M.Reading(added=())) == [2, 9, 10, 14, 17]
    assert still_open(M.Reading()) == still_open(M.Reading("2018")) == []


def test_unknown_species_stops(tables):
    """A species without a formula is an error, not a silent zero."""
    with pytest.raises(KeyError, match="XYZ"):
        M.element_balance({1: M.Reaction("CELL", {"XYZ": 1.0}, 1.0, 0, 0.0)}, tables.formulas)


def test_pine_against_check_values_and_claims(tables):
    """One fast solve: pine at the conditions of Table 2, completed and as printed."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name").value
    lab = M.Lab(tables)
    full, printed = (M.Case(r, PINE, 80.0, M.TE_TABLE2) for r in (M.Reading(), M.Reading(added=())))
    lab.need([full, printed])
    assert abs(lab.final(full)["LVG"] / cv["pine_LVG"] - 1) < 1e-6
    assert abs(lab.residue(printed) / cv["pine_residue_printed"] - 1) < 1e-6
    lost = sum(m for _, m in PINE) - sum(lab.final(printed).values())
    assert abs(lost / load_claims(PAGE)["lost_pine"] - 1) < 1e-6


def test_wrong_feed_stops(tables):
    """The grass hemicellulose is not in the 2017 table: the case stops instead of leaving it as residue."""
    with pytest.raises(ValueError, match="XYGR"):
        M.RampMarch(tables, [M.Case(M.Reading(), (("XYGR", 1.0),), 80.0, M.TE_TABLE2)])
