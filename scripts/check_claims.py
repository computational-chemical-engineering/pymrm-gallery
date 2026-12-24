#!/usr/bin/env python3
"""Check the claims of pages migrated to agreement.json format 2.

    python scripts/check_claims.py

For every page whose committed ``agreement.json`` is format 2
(docs/claims-design.md):

1. **Admissible values.** A ``value`` claim must exceed its measured noise:
   ``rtol*|x0| + atol >= 100 * spread``, with the spread from
   ``docs/reproducibility/spread.json``. A value that fails this is a bound or
   needs better numerics.
2. **Quoted precision.** Every prose literal (``quoted``, and README numbers
   tagged ``<!-- claim: name -->``) must have ``unit >= 10 * spread``. Closing
   markup (``**``, a backtick, ``$``), a unit of the list ``UNITS``
   and a trailing "at most" or "at least" may stand between number and tag.
3. **Tagged README numbers** pass the same rule as ``Claims.says``.
4. **No ABS_FLOOR prose.** A migrated page protects every claim by its kind,
   so text saying a metric is below ``ABS_FLOOR`` or outside CI is stale.

A tag that follows words ("in all six cases <!-- claim: n -->") is counted, not
compared; ``--unread`` lists these tags.

Pages still in format 1 are skipped.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))
from gallery_utils import _NUM, _says_ok, parse_literal  # noqa: E402

SPREAD = ROOT / "docs" / "reproducibility" / "spread.json"
PHRASE = r"(?:\b(?:below|under|less than|at most|above|over|more than|at least)\s+)?"
# Units that may stand between a number and its tag. Longest first: "cm" before "c".
UNITS = sorted([
    "percentage points", "points", "point", "wt%", "vol%", "mol%", "K", "°C", "degC", "C", "Pa", "hPa", "kPa",
    "MPa", "GPa", "bar", "mbar", "atm", "m", "dm", "cm", "mm", "µm", "μm", "um", "nm", "s", "ms", "min", "h", "d",
    "kg", "g", "mg", "t", "mol", "mmol", "kmol", "M", "mM", "µM", "μM", "nM", "J", "kJ", "MJ", "W", "kW", "eV", "V",
    "mV", "A", "mA", "px", "times", "-fold", "fold"], key=len, reverse=True)
UNIT = rf"(?:{'|'.join(map(re.escape, UNITS))})(?:/[\w²³]+)?(?![\w%])"
CLOSE = r"[*`$]*"
TAIL = rf"{CLOSE}(?:[ \t]*\n?[ \t]*{UNIT})?{CLOSE}(?:\s+at (?:most|least))?{CLOSE}"
TAG = re.compile(rf"({PHRASE}{_NUM}\s*%?)(?P<tail>{TAIL})"
                 r"\s*<!--\s*claim:\s*([\w.\-]+)\s*-->", re.I)
ANY_TAG = re.compile(r"<!--\s*claim:\s*([\w.\-]+)\s*-->", re.I)
STALE = re.compile(r"ABS_FLOOR|outside (?:the )?CI|below (?:the )?(?:CI'?s? )?floor", re.I)


def spreads() -> dict:
    if not SPREAD.is_file():
        return {}
    return json.loads(SPREAD.read_text(encoding="utf-8"))["pages"]


def readme_tags(text: str) -> tuple[list[tuple[str, str, bool]], list[str]]:
    """The tagged numbers of a README and the tags without a number before them.

    Returns
    -------
    tags : list of (literal, name, points)
        ``points`` is true for a number in (percentage) points, which a claim may
        hold as a fraction.
    unread : list of str
        Names of the tags that follow words instead of a number.
    """
    tags, ends = [], set()
    for m in TAG.finditer(text):
        tail = m.group("tail").lower()
        after = re.search(r"at (?:most|least)", tail)
        lit = f"{after.group()} {m.group(1)}" if after else m.group(1)
        tags.append((lit, m.group(3), "point" in tail))
        ends.add(m.end())
    return tags, [m.group(1) for m in ANY_TAG.finditer(text) if m.end() not in ends]


def literal_ok(lit: str, points: bool, claim: dict) -> bool:
    """Whether a README literal agrees with its claim, points also as a fraction."""
    return _says_ok(parse_literal(lit), claim) or (points and _says_ok(parse_literal(f"{lit} %"), claim))


def check_page(page_dir: Path, spread: dict) -> list[str]:
    path = page_dir / "agreement.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != 2:
        return []
    page, problems = page_dir.name, []
    metrics, sp = data["metrics"], spread.get(page_dir.name, {})
    if data.get("breaks_required") is False:
        missing = data.get("unbroken")
        print(f"WARN {page}: breaks_required is false; claims with no failing break row: "
              + (", ".join(missing) if missing else "not recorded"))

    for name, c in metrics.items():
        s = sp.get(name, {}).get("abs")
        if c["kind"] == "value" and s is not None:
            allowed = c["rtol"] * abs(c["value"]) + c.get("atol", 0.0)
            if allowed < 100 * s:
                problems.append(f"{page}: value {name} tolerance {allowed:.3g} is not 100x its "
                                f"measured spread {s:.3g}; make it a bound or fix the numerics")

    quoted = [(name, lit, "notebook") for name, lits in data.get("quoted", {}).items()
              for lit in lits]
    readme = page_dir / "README.md"
    if readme.is_file():
        for lit, name, points in readme_tags(readme.read_text(encoding="utf-8"))[0]:
            if name not in metrics:
                problems.append(f"{page}: README tags unknown claim {name!r}")
                continue
            if not literal_ok(lit, points, metrics[name]):
                problems.append(f"{page}: README says {lit!r} for {name}, "
                                f"computed {metrics[name]['value']!r}")
            quoted.append((name, lit, "README"))
    for name, lit, where in quoted:
        s = sp.get(name, {}).get("abs")
        if s is None:
            continue
        unit = parse_literal(lit)["unit"]
        if parse_literal(lit)["op"] == "eq" and unit < 10 * s:
            problems.append(f"{page}: {where} quotes {lit!r} for {name}; its last place "
                            f"{unit:.1g} is below 10x the measured spread {s:.3g}")

    for f in (readme, page_dir / "meta.yaml"):
        if f.is_file():
            for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                if STALE.search(line):
                    problems.append(f"{page}: {f.name}:{i} mentions ABS_FLOOR or 'outside CI', "
                                    "stale on a format 2 page")
    return problems


def unread_tags(page_dir: Path) -> list[str]:
    """The README tags of a page that follow words, as ``page: claim``."""
    readme = page_dir / "README.md"
    text = readme.read_text(encoding="utf-8") if readme.is_file() else ""
    return [f"{page_dir.name}: {name}" for name in readme_tags(text)[1]]


def main() -> int:
    spread = spreads()
    problems, migrated, unread = [], 0, []
    for page_dir in sorted((ROOT / "pages").glob("*/")):
        if not (page_dir / "agreement.json").is_file():
            continue
        problems += check_page(page_dir, spread)
        if json.loads((page_dir / "agreement.json").read_text()).get("format") == 2:
            migrated += 1
            unread += unread_tags(page_dir)
    for p in problems:
        print(f"FAIL {p}")
    if "--unread" in sys.argv[1:]:
        print("\n".join(f"UNREAD {u}" for u in unread))
    print(f"{migrated} page(s) in format 2 checked, {len(problems)} problem(s); "
          f"{len(unread)} README tag(s) follow words and are not compared")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
