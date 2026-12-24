"""Tests for scripts/check_claims.py on a fixture page."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_claims", ROOT / "scripts" / "check_claims.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)


def page(tmp_path, readme=""):
    d = tmp_path / "X1.1-fixture"
    d.mkdir()
    (d / "agreement.json").write_text(json.dumps({"format": 2, "metrics": {
        "err": {"kind": "value", "value": 0.7186, "rtol": 0.05},
        "res": {"kind": "bound", "value": 1e-11, "max": 1e-8, "basis": "tolerance"}},
        "quoted": {"err": ["0.7186"]}}))
    (d / "README.md").write_text(readme)
    return d


def test_clean(tmp_path):
    d = page(tmp_path, "error 0.72<!-- claim: err --> and residual below 1e-8 <!-- claim: res -->")
    assert cc.check_page(d, {"X1.1-fixture": {"err": {"abs": 1e-7}}}) == []


def test_problems(tmp_path):
    d = page(tmp_path, "error 0.69<!-- claim: err -->, residual below 1e-10<!-- claim: res -->,"
                       " and one metric is below ABS_FLOOR")
    p = cc.check_page(d, {"X1.1-fixture": {"err": {"abs": 1e-3}}})
    text = "\n".join(p)
    assert "not 100x" in text                  # 5 % of 0.7186 < 100 * 1e-3
    assert "README says '0.69'" in text
    assert "README says 'below 1e-10'" in text
    assert "last place" in text                # 0.7186 quoted, spread 1e-3
    assert "ABS_FLOOR" in text


def test_bound_word_inside_another_word(tmp_path):
    # learnings row 164: 'cover 0.72' was read as 'over 0.72' and failed an exact claim
    d = page(tmp_path, "the windows cover 0.72<!-- claim: err --> of the range; "
                       "a discover 1e-11<!-- claim: res --> case")
    p = "\n".join(cc.check_page(d, {"X1.1-fixture": {"err": {"abs": 1e-7}}}))
    assert "over" not in p and "under" not in p


def test_number_with_a_unit_before_its_tag(tmp_path):
    # until 2026-12-24 a unit or closing markup between number and tag hid the number from the check
    good = ("**0.72** <!-- claim: err -->, 0.72 K <!-- claim: err -->, `T = 0.72`\n<!-- claim: err -->, 72 points "
            "<!-- claim: err -->, 0.72 W/m <!-- claim: err -->, 1e-8 kPa at most <!-- claim: res -->")
    tags, unread = cc.readme_tags(good)
    assert len(tags) == 6 and unread == []
    assert cc.check_page(page(tmp_path, good), {}) == []


def test_wrong_number_with_a_unit_is_found(tmp_path):
    bad = ("0.69 K <!-- claim: err -->, **0.68** <!-- claim: err -->, 60 percentage points <!-- claim: err -->, "
           "1e-10 at most <!-- claim: res -->")
    p = cc.check_page(page(tmp_path, bad), {})
    assert len(p) == 4 and "at most 1e-10" in p[-1]


def test_tag_after_words_is_listed_not_read(tmp_path):
    tags, unread = cc.readme_tags("in all six cases <!-- claim: err -->; the 97 rows give three <!-- claim: res -->")
    assert tags == [] and unread == ["err", "res"]
