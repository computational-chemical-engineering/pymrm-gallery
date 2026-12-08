"""Tests for the page metadata written by scripts/prepare_site.py."""

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_site  # noqa: E402


def test_page_metadata_year_decade_and_doi():
    ref = {"authors": ["Ranz, W. E.", "Marshall, W. R."], "year": 1952,
           "doi": "10.1000/x"}
    meta = prepare_site.page_metadata("A3.5", "2026-11-01", ref)
    assert meta["paper-year"] == "1952"
    assert meta["categories"] == ["decade:1950s"]
    assert meta["paper-citation"] == "Ranz and Marshall (1952)"
    assert meta["paper-doi"] == "10.1000/x"
    # the written file must parse back to the same values
    assert yaml.safe_load(yaml.safe_dump(meta, sort_keys=False)) == meta


def test_page_metadata_without_doi_and_many_authors():
    ref = {"authors": ["Henze, M.", "Grady, C.", "Gujer, W."], "year": 1987}
    meta = prepare_site.page_metadata("J4.8", "2026-11-01", ref)
    assert meta["paper-citation"] == "Henze et al. (1987)"
    assert "paper-doi" not in meta


def test_every_page_has_a_paper_year():
    refs = prepare_site.references(ROOT)
    pages = sorted(p.parent.name for p in (ROOT / "pages").glob("*/index.ipynb"))
    missing = [p for p in pages
               if not isinstance(refs.get(p.split("-", 1)[0], {}).get("year"), int)]
    assert not missing


def test_notebook_links_colab_and_download():
    links = prepare_site.notebook_links("A2.4-tanks-in-series", "gallery-2026.12.09")
    colab = ("https://colab.research.google.com/github/computational-chemical-engineering/"
             "pymrm-gallery/blob/gallery-2026.12.09/pages/A2.4-tanks-in-series/index.ipynb")
    assert links["colab-url"] == colab
    assert links["notebook-download"] == "A2.4-tanks-in-series.ipynb"
    assert links["resources"] == ["A2.4-tanks-in-series.ipynb"]
    assert [(o["text"], o["href"]) for o in links["other-links"]] == [
        ("Open in Colab", colab), ("Download notebook", "A2.4-tanks-in-series.ipynb")]
    assert yaml.safe_load(yaml.safe_dump(links, sort_keys=False)) == links


def test_site_shows_the_notebook_links():
    """The badges and the margin-link download fix stay wired into the site."""
    quarto = yaml.safe_load((ROOT / "_quarto.yml").read_text(encoding="utf-8"))
    html = quarto["format"]["html"]
    assert "templates/quarto/title-metadata.html" in html["template-partials"]
    assert "templates/quarto/notebook-download.html" in html["include-after-body"]
    partial = (ROOT / "templates/quarto/title-metadata.html").read_text(encoding="utf-8")
    assert "$colab-url$" in partial and "$notebook-download$" in partial
