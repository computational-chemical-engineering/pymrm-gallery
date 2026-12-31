"""Refit the front model for other closures, conditions and wall models.

Writes ``data/scan.csv``: per row the fit without heat loss and the fit to the
front speed and to the bed temperature 145 mm behind the front. Run it with
``python make_scan.py`` (about ten minutes). The page repeats three rows.

``python make_scan.py extra`` adds only the rows of the cases tried at a low
zeta, with other tubes, a second fit at 4.6 particle sizes and other fit
distances to an existing ``data/scan.csv``.

``python make_scan.py no_loss [--part FILE] [CONDITIONS]`` writes
``data/no_loss.csv``: fronts without heat loss to the wall at the eight
conditions with a bed temperature, each fitted to its measured speed, for nine
sets of the inputs that the paper does not print, with the mixing length raised
from 0.5 particle sizes until no fit is found (about 8 minutes per condition).
With ``--part`` the rows go to that file instead; ``python make_scan.py merge
OUT PART ...`` joins parts.

``python make_scan.py with_loss [--part FILE] [CONDITIONS]`` writes
``data/with_loss.csv``: the same test with heat loss to the wall. Every front is
fitted to the measured speed and to the middle of the band 145 mm behind the
front (at C5 also with a tube that stores heat), for eight sets of the inputs,
with the mixing length raised in steps (about 5 minutes per condition).
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from model import (CONDITIONS, TG, BarkFront, Closures,  # noqa: E402
                   StoringTube, fit_to_tail, fit_without_wall, make_tube)

COLUMNS = ["kind", "label", "condition", "mixing_over_dp", "speed_mm_min", "target_K",
           "zeta_no_wall", "T145_no_wall_K", "Tmax_no_wall_K", "char_gone_no_wall",
           "zeta", "wall_W_m2_K", "outer_W_m2_K", "wall_share", "Tgas145_K",
           "T240_K", "char_gone", "speed_wall_removed_mm_min",
           "rms_T145_others_K", "rms_ln_speed_others", "others_burning",
           "fit_distance_mm"]
NO_LOSS_COLUMNS = ["condition", "inputs", "mixing_over_dp", "zeta", "speed_mm_min",
                   "T060_K", "T100_K", "T145_K", "T240_K"]
WITH_LOSS_COLUMNS = ["condition", "inputs", "mixing_over_dp", "zeta", "wall_W_m2_K",
                     "wall_share", "T060_K", "T100_K", "T145_K", "T240_K"]
NO_LOSS_CONDITIONS = ["C9", "C2", "C10", "C5", "C11", "C3", "C6", "C4"]

CO2 = {"char_to_co": 0.0}
SLOW = {"f_co2": 1 / 3, "f_steam": 1 / 3}
FAST = {"f_co2": 3.0, "f_steam": 3.0}
#: label: (closures, score the other conditions as well)
SINGLE = {
    "base": ({}, True),
    "void fraction 0.4": ({"void": 0.4}, False),
    "ka dp 0.35": ({"ka_dp": 0.35}, False),
    "ka dp 1": ({"ka_dp": 1.0}, False),
    "gasification x 1/3": (SLOW, False),
    "gasification x 3": (FAST, False),
    "other reading of Table 3": ({"f_co2": 0.273, "f_steam": 1.113 / 1.67}, False),
    "char burns to CO2": (CO2, False),
    "pyrolysis x 0.3": ({"f_pyrolysis": 0.3}, False),
    "pyrolysis x 3": ({"f_pyrolysis": 3.0}, False),
    "heat of pyrolysis 0.3 MJ/kg": ({"heat_pyrolysis": 0.3e6}, False),
    "solid conduction 0.1 W/m/K": ({"ks_const": 0.1}, False),
    "mixing length 1 dp": ({"mixing": 1.0}, False),
    "mixing length 2 dp": ({"mixing": 2.0}, True),
    "mixing length 3 dp": ({"mixing": 3.0}, False),
    "mixing length 4 dp": ({"mixing": 4.0}, True),
    "mixing length 4.4 dp": ({"mixing": 4.4}, False),
    "mixing length 4.6 dp": ({"mixing": 4.6}, True),
    "mixing length 5 dp": ({"mixing": 5.0}, False),
}
TOGETHER = {
    "gasification x 1/3, ka dp 1": ({**SLOW, "ka_dp": 1.0}, False),
    "void 0.4, pyrolysis x 3, heat 0.3 MJ/kg": (
        {"void": 0.4, "f_pyrolysis": 3.0, "heat_pyrolysis": 0.3e6}, False),
    "mixing 2 dp, gasification x 3": ({"mixing": 2.0, **FAST}, False),
    "mixing 2 dp, void 0.4": ({"mixing": 2.0, "void": 0.4}, False),
    "mixing 2 dp, ka dp 0.35": ({"mixing": 2.0, "ka_dp": 0.35}, False),
    "mixing 1 dp, char burns to CO2": ({"mixing": 1.0, **CO2}, False),
    "mixing 1.4 dp, char burns to CO2": ({"mixing": 1.4, **CO2}, False),
    "mixing 1.6 dp, char burns to CO2": ({"mixing": 1.6, **CO2}, False),
    "mixing 1.8 dp, char burns to CO2": ({"mixing": 1.8, **CO2}, True),
    "mixing 2 dp, char burns to CO2": ({"mixing": 2.0, **CO2}, False),
}
#: closures for which the mixing length is fitted at zeta 0.02 without heat loss
LOWEST = {
    "base": {},
    "ka dp 0.35": {"ka_dp": 0.35},
    "gasification x 3": FAST,
    "ka dp 0.35, gasification x 3": {"ka_dp": 0.35, **FAST},
    "ka dp 0.35, gasification x 3, void 0.4": {"ka_dp": 0.35, **FAST, "void": 0.4},
    "ka dp 0.35, gasification x 3, pyrolysis x 3": {
        "ka_dp": 0.35, **FAST, "f_pyrolysis": 3.0},
    "ka dp 0.35, gasification x 3, void 0.4, char burns to CO2": {
        "ka_dp": 0.35, **FAST, "void": 0.4, **CO2},
}
TUBES = [(40.0, 24e3, True), (50.0, 24e3, False), (60.0, 24e3, False),
         (40.0, 12e3, False), (25.0, 24e3, False), (80.0, 12e3, False)]
EXTRA_TUBES = [(100.0, 12e3, False), (150.0, 12e3, False), (100.0, 14e3, False)]
#: inputs of the fronts without heat loss (label: closures)
NO_LOSS = {
    "base": {}, "gasification x 3": FAST, "gasification x 10": {"f_co2": 10.0, "f_steam": 10.0},
    "gasification x 30": {"f_co2": 30.0, "f_steam": 30.0}, "ka dp 0.35": {"ka_dp": 0.35},
    "ka dp 0.35, gasification x 3": {"ka_dp": 0.35, **FAST},
    "ka dp 0.35, gasification x 10": {"ka_dp": 0.35, "f_co2": 10.0, "f_steam": 10.0},
    "char burns to CO2": CO2, "char burns to CO2, gasification x 3": {**CO2, **FAST}}
#: inputs of the fronts with heat loss (label: closures)
WITH_LOSS = {
    "base": {}, "gasification x 1/3": SLOW, "gasification x 3": FAST, "ka dp 0.35": {"ka_dp": 0.35},
    "ka dp 1": {"ka_dp": 1.0}, "ka dp 0.35, gasification x 3": {"ka_dp": 0.35, **FAST},
    "char burns to CO2": CO2, "char burns to CO2, gasification x 3": {**CO2, **FAST}}
FIT_DISTANCES = (60, 80, 100, 120, 170, 200, 240)   # mm behind the front
SPEED, TARGET = 13.48, 898.0        # C5, Fig. 7b and Fig. 5


def measured():
    """Speed (mm/min) and bed temperature 145 mm behind the front, per condition."""
    with open(HERE / "data" / "tinaut-2008-fig6-fig7-fig8.csv", encoding="utf-8") as f:
        speed = {r["condition"]: float(r["Vfront_exp_mm_min"])
                 for r in csv.DictReader(f)}
    with open(HERE / "data" / "tinaut-2008-fig5.csv", encoding="utf-8") as f:
        temp = {r["condition"]: 273 + (float(r["T_low_C"]) + float(r["T_high_C"])) / 2
                for r in csv.DictReader(f) if r["z_m"] == "0.295"}
    return speed, temp


def score_others(front):
    """Scores of the constants of a front at the conditions other than C5."""
    speed, temp = measured()
    dt, dv = [], []
    for name, (size, air) in CONDITIONS.items():
        if name == "C5":
            continue
        tube = None if front.tube is None else StoringTube(
            front.outer, front.tube.capacity, front.tube.conduction)
        other = BarkFront(size, air, front.zeta, front.wall, front.closures,
                          tube).solve(front)
        if other.converged:
            dv.append(np.log(other.speed / speed[name]))
            if name in temp:
                dt.append(other.behind(0.145) - temp[name])
    return {"rms_T145_others_K": f"{np.sqrt(np.mean(np.square(dt))):.1f}",
            "rms_ln_speed_others": f"{np.sqrt(np.mean(np.square(dv))):.4f}",
            "others_burning": str(len(dv))}


def record(kind, label, condition, speed, target, none=None, tail=None,
           closures=None):
    """One row of the table; a fit that was not found leaves blanks."""
    row = dict.fromkeys(COLUMNS, "")
    mixing = (closures or Closures()).mixing
    row.update(kind=kind, label=label, condition=condition,
               mixing_over_dp=f"{mixing:.4g}",
               speed_mm_min=f"{speed:.2f}", target_K=f"{target:.0f}")
    if none is not None:
        row.update(zeta_no_wall=f"{none.zeta:.5f}",
                   T145_no_wall_K=f"{none.behind(0.145):.2f}",
                   Tmax_no_wall_K=f"{none.highest():.2f}",
                   char_gone_no_wall=f"{none.char_gone():.4f}")
    if tail is not None:
        bare = BarkFront(*CONDITIONS[condition], tail.zeta, 0.0, closures).solve()
        row.update(zeta=f"{tail.zeta:.5f}", wall_W_m2_K=f"{tail.wall:.3f}",
                   outer_W_m2_K=f"{tail.outer:.3f}" if tail.tube else "",
                   wall_share=f"{tail.wall_share():.4f}",
                   Tgas145_K=f"{tail.behind(0.145, TG):.1f}",
                   T240_K=f"{tail.behind(0.24):.2f}",
                   char_gone=f"{tail.char_gone():.4f}",
                   speed_wall_removed_mm_min=f"{bare.speed:.3f}"
                   if bare.converged else "")
    return row


def attempt(function, *args, starts=(None,), **kwargs):
    """The first fit that converges from the given starts, or None."""
    for start in starts:
        try:
            return function(*args, start=start, **kwargs)
        except RuntimeError:
            continue
    return None


def closure_rows(kind, table, none0, tail0):
    """Both fits at C5 for every set of closures; each may start at the last one."""
    rows, last = [], tail0
    for label, (options, score) in table.items():
        c = Closures(**options)
        none = attempt(fit_without_wall, "C5", SPEED, c, starts=(none0,))
        tail = attempt(fit_to_tail, "C5", SPEED, TARGET, c, starts=(tail0, last))
        row = record(kind, label, "C5", SPEED, TARGET, none, tail, c)
        if score and tail is not None:
            row.update(score_others(tail))
        last = tail or last
        rows.append(row)
        print(row, flush=True)
    return rows


def lowest_no_wall(options, zeta=0.02, start=None):
    """Front without heat loss at a given zeta; the mixing length sets its speed."""
    state = [start]

    def gap(mixing):
        front = BarkFront(*CONDITIONS["C5"], zeta, 0.0,
                          Closures(**{**options, "mixing": mixing})).solve(state[0])
        if not front.converged:
            raise RuntimeError("no front at this mixing length")
        state[0] = front
        return front.speed - SPEED

    mixing = brentq(gap, 1.0, 6.0, xtol=1e-4)
    gap(mixing)
    return state[0]


def tail_fit_at(options, bracket, start, zeta=0.02):
    """Fit to speed and temperature at a given zeta: wall and mixing length."""
    state = [start]

    def gap(mixing):
        front = BarkFront(*CONDITIONS["C5"], zeta, state[0].wall,
                          Closures(**{**options, "mixing": mixing})).solve(state[0])
        state[0] = front.fit(SPEED, vary=[2])
        return front.behind(0.145) - TARGET

    gap(brentq(gap, *bracket, xtol=1e-5))
    return state[0]


def tube_rows(none0, tubes=TUBES):
    """Fits with a tube that stores heat."""
    rows, last = [], None
    for wall, capacity, score in tubes:
        starts = (last, None) if last is not None and capacity > 20e3 else (None, last)
        outer = 6.0 if last is None else max(last.outer, 0.5)
        tail = attempt(fit_to_tail, "C5", SPEED, TARGET, starts=starts,
                       tube=make_tube(capacity, outer), wall=wall)
        last = tail or last
        row = record("tube", f"tube {wall:.0f} W/m2/K, {capacity / 1e3:.0f} kJ/m2/K",
                     "C5", SPEED, TARGET, none0, tail)
        if score and tail is not None:
            row.update(score_others(tail))
        rows.append(row)
        print(row, flush=True)
    return rows


def fig4_curve():
    """Distance behind the front (mm) and bed temperature (K) of Fig. 4, as the page reads them."""
    with open(HERE / "data" / "tinaut-2008-fig4.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["t_400C_s"]) for r in rows])
    behind = 30.0 * 7 / (t[-1] - t[0]) * (2690 - t)
    temp = np.array([float(r["T_at_2690s_C"]) for r in rows]) + 273.0
    return behind, temp


def fit_at_low_zeta(options, target, start, zeta=0.02):
    """Fit to speed and to a bed temperature at a given zeta: mixing length and wall.

    Starts from the front without loss at that zeta and raises the mixing length
    until the bed temperature 145 mm behind the front falls to the target."""
    low = lowest_no_wall(options, zeta, start)
    state = [low]

    def gap(mixing):
        front = BarkFront(*CONDITIONS["C5"], zeta, state[0].wall,
                          Closures(**{**options, "mixing": mixing})).solve(state[0])
        state[0] = front.fit(SPEED, vary=[2])
        return state[0].behind(0.145) - target

    first, step = low.closures.mixing, 0.1
    if gap(first) < 0:
        raise RuntimeError("the front without loss is already below the target")
    while True:
        try:
            below = gap(first + step) < 0
        except RuntimeError:
            step /= 2
            if step < 1e-3:
                raise
            continue
        if below:
            break
        first += step
    gap(brentq(gap, first, first + step, xtol=1e-5))
    return state[0]


def extra_rows(none0, tail0):
    """Rows for the cases tried at a low zeta, other tubes, the second fit at 4.6 particle sizes and other fit distances."""
    rows = []
    cases = (("zeta 0.02, ka dp 0.35, gasification x 3", {"ka_dp": 0.35, **FAST}, TARGET),
             ("zeta 0.02, mean bed 950 K", {}, 950.0), ("zeta 0.02, mean bed 1000 K", {}, 1000.0))
    for label, options, target in cases:
        tail = fit_at_low_zeta(options, target, none0)
        rows.append(record("low zeta", label, "C5", SPEED, target, None, tail, tail.closures))
        print(rows[-1], flush=True)
    rows += tube_rows(none0, TUBES + EXTRA_TUBES)[len(TUBES):]   # the chain of starts runs through the first six
    front = tail0
    for mixing in (1.0, 2.0, 3.0, 4.0, 4.4, 4.5, 4.6):
        front = fit_to_tail("C5", SPEED, TARGET, Closures(mixing=mixing), front)
    rows.append(record("closure", "mixing length 4.6 dp, second fit", "C5", SPEED, TARGET,
                       attempt(fit_without_wall, "C5", SPEED, Closures(mixing=4.6), starts=(none0,)),
                       front, front.closures))
    print(rows[-1], flush=True)
    behind, temp = fig4_curve()
    with open(HERE / "data" / "tinaut-2008-fig5.csv", encoding="utf-8") as f:
        band = {round(1e3 * (float(r["z_m"]) - 0.15)): 273 + (float(r["T_low_C"]) + float(r["T_high_C"])) / 2
                for r in csv.DictReader(f) if r["condition"] == "C5"}
    last = tail0
    for distance in FIT_DISTANCES:
        target = band.get(distance, np.interp(distance, behind[::-1], temp[::-1]))
        tail = fit_to_tail("C5", SPEED, target, start=tail0, distance=distance / 1e3)
        rows.append(record("distance", f"fit at {distance} mm", "C5", SPEED, target, None, tail))
        rows[-1]["fit_distance_mm"] = str(distance)
        last = tail
        print(rows[-1], flush=True)
    return rows


def no_loss_rows(condition, speed):
    """Fronts without heat loss at one condition, each fitted to the measured speed.

    For every set of inputs the mixing length starts at 0.5 particle sizes and
    is raised, in steps that halve, until no fit is found. A front that moves
    the temperature 145 mm behind it by more than 80 K in one step, or whose zeta
    leaves 1e-6 to 3, ends the series."""
    rows, positions = [], np.array([0.06, 0.10, 0.145, 0.24])
    for label, options in NO_LOSS.items():
        try:
            front = fit_without_wall(condition, speed, Closures(**options, mixing=0.5))
        except RuntimeError:
            print(condition, label, "no fit", flush=True)
            continue
        mixing, step, tries = 0.5, 0.2 if "char_to_co" in options else 0.4, 0
        while True:
            rows.append(dict(zip(NO_LOSS_COLUMNS, [
                condition, label, f"{mixing:.3f}", f"{front.zeta:.6f}", f"{front.speed:.3f}",
                *[f"{x:.2f}" for x in front.behind(positions)]])))
            moved = False
            while step > 1e-2 and tries < 45:
                tries += 1
                try:
                    other = fit_without_wall(condition, speed, Closures(**options, mixing=mixing + step), front)
                    if 1e-6 < other.zeta < 3 and abs(other.behind(0.145) - front.behind(0.145)) < 80:
                        moved = True
                        break
                except RuntimeError:
                    pass
                step /= 2
            if not moved:
                break
            front, mixing = other, mixing + step
        print(condition, label, "rows", len(rows), "last mixing", f"{mixing:.2f}", flush=True)
    return rows


def with_loss_rows(condition, speed, target, seed):
    """Fronts with heat loss at one condition, each fitted to the measured speed and the bed temperature 145 mm behind the front.

    The mixing length starts at 0.5 particle sizes and is raised in steps that
    halve (0.5, or 0.25 with char burning to CO2) until the step is below 0.015,
    the mixing length reaches 16 or the fit leaves zeta 1e-4 to 3 or has no wall
    loss. At C5 also fits with a tube that stores heat, with 12 to 300 W/m2/K
    between bed and tube."""
    rows, positions = [], np.array([0.06, 0.10, 0.145, 0.24])

    def add(label, mixing, front):
        rows.append(dict(zip(WITH_LOSS_COLUMNS, [
            condition, label, f"{mixing:.3f}", f"{front.zeta:.5f}", f"{front.wall:.3f}",
            f"{front.wall_share():.4f}", *[f"{x:.1f}" for x in front.behind(positions)]])))

    for label, options in WITH_LOSS.items():
        try:
            front = fit_to_tail(condition, speed, target, Closures(**options, mixing=0.5), seed)
        except RuntimeError:
            print(condition, label, "no fit", flush=True)
            continue
        mixing, step, tries = 0.5, 0.25 if "char_to_co" in options else 0.5, 0
        add(label, mixing, front)
        while step > 0.015 and mixing < 16 and tries < 60:
            tries += 1
            try:
                other = fit_to_tail(condition, speed, target, Closures(**options, mixing=mixing + step), front)
                if not (1e-4 < other.zeta < 3 and other.wall > 0):
                    raise RuntimeError("fit outside the range")
            except RuntimeError:
                step /= 2
                continue
            front, mixing = other, mixing + step
            add(label, mixing, front)
        print(condition, label, "last mixing", f"{mixing:.2f}", flush=True)
    if condition == "C5":
        for mixing in (0.5, 2.0, 3.0, 4.0):
            for capacity in (12e3, 24e3, 48e3):
                for wall in (12.0, 24.0, 40.0, 80.0):
                    try:
                        front = fit_to_tail(condition, speed, target, Closures(mixing=mixing),
                                            tube=make_tube(capacity), wall=wall)
                    except RuntimeError:
                        continue
                    add(f"tube {capacity / 1e3:.0f} kJ/m2/K, {wall:.0f} W/m2/K", mixing, front)
        for mixing, wall, front in strong_tube_fits(speed, target):
            add(f"tube 12 kJ/m2/K, {wall:.0f} W/m2/K", mixing, front)
    return rows


def strong_tube_fits(speed, target, mixings=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0), walls=(150.0, 200.0, 300.0)):
    """Fits at C5 with a tube of 12 kJ/m2/K and a high coefficient between bed and tube, as (mixing length, coefficient, front).

    Each series starts from the fit at 80 W/m2/K and uses every fit as the start of the next one."""
    fits, tube = [], make_tube(12e3)
    for mixing in mixings:
        front = fit_to_tail("C5", speed, target, Closures(mixing=mixing), tube=tube, wall=80.0)
        for wall in (115.0, *walls):
            front = fit_to_tail("C5", speed, target, Closures(mixing=mixing), front, tube=tube, wall=wall)
            if wall in walls:
                fits.append((mixing, wall, front))
    return fits


def write_rows(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def no_loss_main(argv):
    """The fronts without heat loss, for the given conditions or all eight."""
    part = argv[argv.index("--part") + 1] if "--part" in argv else None
    names = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] != "--part")]
    speeds = measured()[0] | {"C5": SPEED}
    rows = []
    for name in names or NO_LOSS_CONDITIONS:
        rows += no_loss_rows(name, speeds[name])
    write_rows(part or HERE / "data" / "no_loss.csv", NO_LOSS_COLUMNS, rows)


def with_loss_main(argv):
    """The fronts with heat loss, for the given conditions or all eight."""
    part = argv[argv.index("--part") + 1] if "--part" in argv else None
    names = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] != "--part")]
    speeds, targets = measured()
    speeds, targets = speeds | {"C5": SPEED}, targets | {"C5": TARGET}
    seed = fit_to_tail("C5", SPEED, TARGET)
    rows = []
    for name in names or NO_LOSS_CONDITIONS:
        rows += with_loss_rows(name, speeds[name], targets[name], seed)
    write_rows(part or HERE / "data" / "with_loss.csv", WITH_LOSS_COLUMNS, rows)


def merge_main(argv):
    """Join part files in the order of the conditions; the columns are those of the first part."""
    rows = []
    for path in argv[1:]:
        with open(path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            columns = reader.fieldnames
            rows += list(reader)
    rows.sort(key=lambda r: NO_LOSS_CONDITIONS.index(r["condition"]))
    write_rows(argv[0], columns, rows)


def main():
    """Compute all rows and write the CSV file."""
    none0 = fit_without_wall("C5", SPEED)
    tail0 = fit_to_tail("C5", SPEED, TARGET)
    rows = closure_rows("closure", SINGLE, none0, tail0)
    rows += closure_rows("together", TOGETHER, none0, tail0)
    for label, options in LOWEST.items():
        front = lowest_no_wall(options, start=none0)
        rows.append(record("lowest", label, "C5", SPEED, TARGET, front,
                           closures=front.closures))
    for label, options, bracket in (("char to CO", {}, (4.5, 4.9)),
                                    ("char to CO2", CO2, (1.7, 1.95))):
        near = tail0
        for mixing in np.linspace(0.5, bracket[0], 8):
            near = fit_to_tail("C5", SPEED, TARGET,
                               Closures(**options, mixing=float(mixing)), near)
        tail = tail_fit_at(options, bracket, near)
        rows.append(record("edge", f"zeta 0.02, {label}", "C5", SPEED, TARGET,
                           None, tail, tail.closures))
        rows[-1].update(score_others(tail))
        print(rows[-1], flush=True)
    for temp in (876.0, 923.0, 950.0, 1000.0, 1043.0):
        tail = attempt(fit_to_tail, "C5", SPEED, temp, starts=(tail0,))
        rows.append(record("mean bed", f"mean bed {temp:.0f} K", "C5", SPEED, temp,
                           none0, tail))
    rows += tube_rows(none0)
    speeds, temps = measured()
    for name, temp in temps.items():
        if name != "C5":
            rows.append(record(
                "condition", f"condition {name}", name, speeds[name], temp,
                attempt(fit_without_wall, name, speeds[name], starts=(none0,)),
                attempt(fit_to_tail, name, speeds[name], temp, starts=(tail0,))))
    rows += extra_rows(none0, tail0)
    write_rows(HERE / "data" / "scan.csv", COLUMNS, rows)
    print(len(rows), "rows")


def extra_main():
    """Add the extra rows to an existing scan.csv."""
    none0 = fit_without_wall("C5", SPEED)
    tail0 = fit_to_tail("C5", SPEED, TARGET)
    new = extra_rows(none0, tail0)
    with open(HERE / "data" / "scan.csv", encoding="utf-8") as f:
        old = [r for r in csv.DictReader(f) if r["label"] not in {n["label"] for n in new}]
    write_rows(HERE / "data" / "scan.csv", COLUMNS, [dict.fromkeys(COLUMNS, "") | r for r in old] + new)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "scan"
    {"scan": main, "extra": extra_main, "no_loss": lambda: no_loss_main(sys.argv[2:]),
     "with_loss": lambda: with_loss_main(sys.argv[2:]),
     "merge": lambda: merge_main(sys.argv[2:])}[mode]()
