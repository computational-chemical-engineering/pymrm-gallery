"""Tests for the page split of scripts/run_pages.py (--part=k/n)."""

import importlib.util
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def rp():
    """The script as a module; it sets environment defaults on import, undone here."""
    import os
    import sys
    saved = dict(os.environ)
    old_argv = sys.argv
    sys.argv = ["run_pages.py"]
    try:
        spec = importlib.util.spec_from_file_location("run_pages", ROOT / "scripts" / "run_pages.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.argv = old_argv
        os.environ.clear()
        os.environ.update(saved)
    return module


def test_every_page_of_the_gallery_is_in_exactly_one_part(rp):
    pages = {p.parent.name: rp.runtime(p.parent) for p in (ROOT / "pages").glob("*/index.ipynb")}
    parts = rp.split(pages, 4)
    assert sorted(p for part in parts for p in part) == sorted(pages)
    load = [sum(pages[p] for p in part) for part in parts]
    assert max(load) - min(load) <= max(pages.values())


def test_split_does_not_depend_on_the_order_of_the_pages(rp):
    pages = {"a": 5.0, "b": 5.0, "c": 3.0, "d": 60.0}
    assert rp.split(pages, 3) == rp.split(dict(reversed(pages.items())), 3)


def test_page_without_a_runtime_counts_as_a_minute(rp, tmp_path):
    assert rp.runtime(tmp_path) == 60.0
    (tmp_path / "meta.yaml").write_text("runtime_seconds: null\n")
    assert rp.runtime(tmp_path) == 60.0


def test_part_argument(rp):
    assert rp.part_arg([]) is None and rp.part_arg(["900", "--changed"]) is None
    assert rp.part_arg(["--part=4/4"]) == (4, 4)
    for bad in (["--part=0/4"], ["--part=5/4"], ["--part"], ["--part=1/4", "--part=2/4"]):
        with pytest.raises(SystemExit):
            rp.part_arg(bad)


def test_workflow_runs_every_part_once():
    wf = (ROOT / ".github" / "workflows" / "execute.yml").read_text(encoding="utf-8")
    matrix = yaml.safe_load(wf)["jobs"]["notebooks"]["strategy"]["matrix"]
    n = int(re.search(r"--part=\$\{\{ matrix\.part \}\}/(\d+)", wf)[1])
    assert matrix["job"] == ["locked", "latest"] and matrix["part"] == list(range(1, n + 1))


@pytest.mark.parametrize("argv", [["--help"], ["-h"], ["--changed", "--help"]])
def test_help_runs_no_page(rp, argv, capsys):
    with pytest.raises(SystemExit) as stop:
        rp.check_args(argv)
    assert stop.value.code == 0
    assert "--part=2/4" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["--chnaged"], ["pages/A1.1-ergun-pressure-drop"], ["-x"]])
def test_unknown_argument_stops(rp, argv):
    with pytest.raises(SystemExit, match="unknown argument"):
        rp.check_args(argv)


@pytest.mark.parametrize("argv", [[], ["--changed"], ["--all"], ["900"], ["--part=2/4"]])
def test_known_arguments_pass(rp, argv):
    assert rp.check_args(argv) is None
