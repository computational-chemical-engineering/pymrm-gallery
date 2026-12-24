"""Iveson and Litster's growth regime map: coordinates, borders and the counts of page J2.10.

Two algebraic groups and digitised tables; no equation is discretised. Every printed constant is in
``PRINTED``; :func:`study` takes one :class:`Config`, so a defect of the break table is one changed field.
"""

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from pymrm.checks import find_roots

PRINTED = {
    "rho_s": 2450.0,                                        # glass, kg/m3 (1998, p. 1514)
    "rho_l": {"water": 997.0, "glycerol": 1256.0},          # kg/m3 (1998, Table 2)
    "eps_wet": {60: 0.373, 31: 0.367, 19: 0.382},           # wet-tapped porosity (1998, Table 1)
    "eps_err": {60: 0.005, 31: 0.004, 19: 0.005},
    "eps_dry": {60: 0.385, 31: 0.380, 19: 0.51},            # dry-tapped porosity (1998, Table 1)
    "eps_pellet": 0.41,                                     # pellets of the yield stress (1998, p. 1515)
    "D": 0.30, "rpm": 30.0,                                 # drum (1998, pp. 1514, 1515)
    "s_rapid": 0.78, "De_steady": 0.02, "De_crumb": 0.2,    # borders of 1998 (pp. 1515, 1516)
    "St_steady": (0.001, 0.003), "St_crumb": 0.1,           # borders of 2001 (pp. 93 to 95)
}
#: Border between rapid growth and the rest as drawn in Fig. 7: s = a + b log10(De), digitised.
DRAWN_LINE = (0.8292, 0.0205)
#: Start of every run in Fig. 6, mm.
START_MM = 2.0
#: The 25 formulations of Fig. 6: binder contents in mL liquid per mL solid.
RUNS = {(60, "water"): (0.441, 0.490, 0.515, 0.539), (60, "glycerol"): (0.441, 0.466, 0.490, 0.539),
        (31, "water"): (0.417, 0.441, 0.466, 0.515), (31, "glycerol"): (0.417, 0.441, 0.449, 0.454, 0.466),
        (19, "water"): (0.441, 0.466, 0.490, 0.515), (19, "glycerol"): (0.417, 0.441, 0.466, 0.490)}
#: Printed inputs of the 2001 drums: powder density, drum diameter, rpm and yield stresses in Pa
#: (2001, Tables 1 and 3, p. 91).
DRUMS_2001 = {"chalcopyrite + water": (3796.0, 0.30, 20.0, (300e3, 305e3)),
              "iron ore + water": (4260.0, 0.475, 20.0, (124e3, 132e3))}
#: Binder contents (g/g) and granule porosities of the same powders (2001, Tables 3 and 4), lowest and highest.
GRANULES_2001 = {"chalcopyrite + water": ((0.105, 0.110), (0.29, 0.31)), "iron ore + water": ((0.08, 0.10), (0.24, 0.29))}


# ---------------------------------------------------------------- the published groups
def saturation(w_mass, eps, rho_s, rho_l):
    """Maximum pore saturation, Eq. 4 of 1998; ``w_mass`` is kg liquid per kg solid."""
    return w_mass * rho_s * (1 - eps) / (rho_l * eps)


def granule_density(w_mass, eps, rho_s, wet=True):
    """Density of a granule of porosity ``eps`` in kg/m3, with its liquid unless ``wet`` is False."""
    return (1 - eps) * rho_s * (1 + (w_mass if wet else 0.0))


def omega_d(rpm, diameter):
    """Collision velocity of 1998, omega D with omega in rad/s: twice the speed of the rim."""
    return 2 * np.pi * rpm / 60 * diameter


def deformation_number(rho_g, velocity, yield_stress):
    """De of 1998, Eq. 6: rho_g U^2 / Y."""
    return rho_g * velocity ** 2 / yield_stress


def stokes_deformation(rho_g, rim_speed, yield_stress):
    """St_def of 2001, Eq. 4: rho_g U^2 / (2 Y) with the speed of the rim."""
    return rho_g * rim_speed ** 2 / (2 * yield_stress)


def area_growth(de, prefactor=2.0):
    """Growth A/A0 - 1 of the face of a rigid-plastic cylinder, Eq. 5 of 1998, by a bracketed root."""
    out = find_roots(lambda a: prefactor * (1 / a - 1 + np.log(a)) - de, 1 + 1e-6, 5.0)
    if len(out["roots"]) != 1:
        raise RuntimeError(f"Eq. 5: {out['message']}")
    return out["roots"][0] - 1


def place_on_map(rpm, diameter, eps_wet_tapped, binder_content, rho_s, rho_l, yield_stress,
                 eps_granule=None, eps_error=0.005):
    """Coordinates of a formulation in a tumbling drum on the maps of 1998 and of 2001.

    Parameters
    ----------
    rpm : float
        Drum speed in revolutions per minute (not rad/s).
    diameter : float
        Drum diameter in m.
    eps_wet_tapped : float or None
        Wet-tapped porosity of the powder, a fraction: the porosity behind the borders of 1998. None when
        it is not known; the saturation of 1998 is then None and De uses the density at ``eps_granule``.
    binder_content : float
        Volume of liquid per volume of solid (g/g times the density of the solid over that of the liquid).
    rho_s, rho_l : float
        Densities of solid and liquid in kg/m3.
    yield_stress : float
        Dynamic yield stress in Pa.
    eps_granule : float, optional
        Measured porosity of the granules, the porosity behind the saturation borders of 2001.
    eps_error : float
        Porosity error whose effect on the saturation is returned.

    Returns
    -------
    dict
        ``map_1998`` and ``map_2001``, each with its own coordinates and borders. Without
        ``eps_granule`` the saturation of 2001 is None and St_def uses the wet-tapped density.

    Raises
    ------
    ValueError
        For a value outside its physical range or, by its size, in another unit, and without any porosity.
    """
    if eps_wet_tapped is None and eps_granule is None:
        raise ValueError("give eps_wet_tapped, eps_granule or both")
    for name, e in (("eps_wet_tapped", eps_wet_tapped), ("eps_granule", eps_granule)):
        if e is not None and not 0 < e < 1:
            raise ValueError(f"{name} = {e}: give the porosity as a fraction between 0 and 1")
    if not (rpm > 0 and diameter > 0 and binder_content > 0):
        raise ValueError("rpm, diameter and binder_content must be positive")
    if min(rho_s, rho_l) < 100:
        raise ValueError("give the densities in kg/m3")
    if not yield_stress >= 1000:
        raise ValueError(f"yield_stress = {yield_stress}: give Pa, not kPa (values below 1 kPa are refused)")
    critical = 60 / (2 * np.pi) * np.sqrt(2 * 9.81 / diameter)
    if rpm >= critical:
        raise ValueError(f"at {rpm} rpm a drum of {diameter} m does not tumble (it centrifuges above {critical:.0f} rpm); "
                         "check the units")
    w, u = binder_content * rho_l / rho_s, omega_d(rpm, diameter)

    def s(e):
        return saturation(w, e, rho_s, rho_l)
    tapped = eps_wet_tapped is not None
    first = {"s": s(eps_wet_tapped) if tapped else None,
             "s_change": s(eps_wet_tapped - eps_error) - s(eps_wet_tapped) if tapped else None,
             "De": deformation_number(granule_density(w, eps_wet_tapped if tapped else eps_granule, rho_s), u, yield_stress),
             "borders": {"rapid growth": "s > 0.78", "steady growth": "0.02 < De < 0.2",
                         "induction": "De < 0.02", "crumb": "De > 0.2"}}
    e2 = eps_wet_tapped if eps_granule is None else eps_granule
    second = {"s": None if eps_granule is None else s(eps_granule),
              "St_def": stokes_deformation(granule_density(w, e2, rho_s), u / 2, yield_stress),
              "borders": {"growth starts": "s between 0.8 and 0.9", "steady against induction": "St_def 0.001 to 0.003",
                          "crumb": "St_def of order 0.1"}}
    return {"map_1998": first, "map_2001": second}


# ---------------------------------------------------------------- the page's study
@dataclass(frozen=True)
class Config:
    """One recipe for the coordinates, one set of borders and one naming of the runs."""

    eps: dict = field(default_factory=lambda: dict(PRINTED["eps_wet"]))
    speed_factor: float = 1.0            # 1: omega D; 0.5: speed of the rim
    de_factor: float = 1.0               # 1: Eq. 6; 0.5: with a factor 1/2
    wet: bool = True                     # granule density with its liquid
    s_rapid: float = PRINTED["s_rapid"]
    de_steady: float = PRINTED["De_steady"]
    de_crumb: float = PRINTED["De_crumb"]
    line: tuple = DRAWN_LINE
    run_31g: tuple = (31, "glycerol", 0.441)
    run_60g: tuple = (60, "glycerol", 0.441)
    runs_31: tuple = (0.417, 0.441, 0.449)   # glycerol contents of the 31 um runs set beside 60 um
    run_31w: tuple = (31, "water", 0.441)
    run_60w: tuple = (60, "water", 0.441)
    y60_factor: float = 1.0              # on the 60 um symbols of Fig. 10
    y60w_factor: float = 1.0             # on the 60 um water symbol of Fig. 10
    fig10_factor: float = 1.0            # on every symbol of Fig. 10
    pellet_31: float = 0.490             # binder content of the 31 um pellets set beside 60 um
    y60g_liquid: str = "glycerol"        # whose yield stresses the 60 um glycerol run gets
    size_31: float = 31.0                # particle size in the normalised growth, um
    relabel: tuple = ()                  # ((size, liquid, binder), regime) pairs that replace a drawn regime
    stokes_two: float = 2.0              # the 2 of rho U^2 / (2 Y)
    stokes_speed: float = 0.5            # rim speed over omega D
    eq5_two: float = 2.0
    s13_shift: float = 0.0               # on the saturations of Fig. 13 of 2001
    solid_density_factor: float = 1.0    # on the powders of 2001
    drawn_factor: float = 0.5            # on the drawn St_def of iron ore and chalcopyrite when the band is tested
    y60_bar_factor: float = 1.0          # on the lower end of the 60 um glycerol bar of Fig. 10


class Tables:
    """The digitised figures as lookups; built from the data frames of the page."""

    def __init__(self, fig5, fig6, fig7, fig8, fig10, fig13):
        self.fig5, self.fig6, self.fig7, self.fig8 = fig5, fig6, fig7, fig8
        self.fig10, self.fig13 = fig10, fig13

    def sizes(self, run):
        """Revolutions and sizes of a run, a list of (revolutions, mm) arrays, one per series."""
        f = self.fig6
        f = f[(f.size_um == run[0]) & (f.liquid == run[1]) & np.isclose(f.binder_mL_per_mL, run[2])]
        return [(g.revolutions.to_numpy(float), g.median_size_mm.to_numpy(float)) for _, g in f.groupby("series")]

    def y5(self, size, liquid, w, col="Y_kPa"):
        """Yield stress of Fig. 5 in kPa at drum binder content ``w`` (pellets: 0.415 for 0.417, 0.464 for 0.466)."""
        f = self.fig5[(self.fig5.size_um == size) & (self.fig5.liquid == liquid)]
        f = f[abs(f.binder_mL_per_mL - w) < 0.0025]
        return float(f[col].iloc[0]) if len(f) else np.nan

    def y10(self, size, liquid, w, col="Y_kPa"):
        """Yield stress of Fig. 10 of the third paper in kPa."""
        f = self.fig10
        f = f[(f.size_um == size) & (f.liquid == liquid) & np.isclose(f.binder_mL_per_mL, w)]
        return float(f[col].iloc[0]) if len(f) else np.nan

    def named7(self):
        """The points of Fig. 7 as dicts; the two that fit two formulations have size 0."""
        out = []
        for r in self.fig7.itertuples():
            known = str(r.size_um) != "?"
            out.append(dict(size=int(r.size_um) if known else 0, liquid=r.liquid,
                            w=float(r.binder_mL_per_mL) if known else np.nan, s=r.s_max, De=r.De,
                            lo=r.De_bar_low, hi=r.De_bar_high, regime=r.regime_drawn))
        return out


def coords(cfg, run, y_kpa):
    """Saturation and De of a run with yield stress ``y_kpa`` under the recipe ``cfg``."""
    size, liquid, wv = run
    rl, rs, eps = PRINTED["rho_l"][liquid], PRINTED["rho_s"], cfg.eps[size]
    w = wv * rl / rs
    u = cfg.speed_factor * omega_d(PRINTED["rpm"], PRINTED["D"])
    return (saturation(w, eps, rs, rl),
            cfg.de_factor * deformation_number(granule_density(w, eps, rs, cfg.wet), u, y_kpa * 1e3))


def implied_yield(run, de):
    """Yield stress in kPa behind a drawn De, by the recipe of the paper."""
    return coords(Config(), run, 1.0)[1] / de


def end_rate(rev, mm):
    """Growth in mm per 1000 revolutions from the start to the last sample (CHOSEN definition)."""
    return (mm[-1] - START_MM) / rev[-1] * 1e3


def undrawn_yield(tab, run, cfg):
    """Estimate of the yield stress in kPa (value, low, high) of a run that Fig. 7 does not show (CHOSEN)."""
    size, liquid, w = run
    if (size, liquid) == (60, "water"):
        # measured at 0.490; carried to w with the trend of 31 and, where Fig. 5 has it, 19 um with water
        base = tab.y10(60, "water", 0.490) * cfg.y60_factor
        r = [tab.y5(d, "water", w) / tab.y5(d, "water", 0.490) for d in (31, 19)]
        r = [x for x in r if np.isfinite(x)]
        return base * np.mean(r), base * min(r), base * max(r)
    if (size, liquid) == (19, "water"):
        y = tab.y5(19, "water", 0.490)
        return y, tab.y10(19, "water", 0.490, "Y_bar_low") * 0.8, tab.y10(19, "water", 0.490, "Y_bar_high")
    if (size, liquid, w) == (60, "glycerol", 0.441):
        src = glycerol_yields(tab)
        return tab.y5(31, "glycerol", 0.441), min(v for _, v, _ in src), max(v for _, v, _ in src)
    d, wm = (60, 0.490) if size == 60 else (31, 0.490)
    if size == 19 and w < 0.47:
        return tab.y5(31, "glycerol", 0.466), tab.y10(19, "glycerol", 0.441), tab.y5(31, "glycerol", 0.490)
    return tuple(tab.y10(d, "glycerol", wm, c) for c in ("Y_kPa", "Y_bar_low", "Y_bar_high"))


def glycerol_yields(tab):
    """Every glycerol yield stress of the two 1998 papers from 0.415 mL/mL up: (source, symbol, lowest end of its bar)."""
    out = []
    for r in tab.fig5[(tab.fig5.liquid == "glycerol") & (tab.fig5.kind == "symbol")].itertuples():
        if r.binder_mL_per_mL > 0.41:
            out.append((f"Fig. 5, 31 um, {r.binder_mL_per_mL:.3f}", r.Y_kPa, r.Y_bar_low))
    for p in tab.named7():
        if p["liquid"] != "glycerol" or p["size"] == 31:
            continue
        run = (p["size"], "glycerol", p["w"]) if p["size"] else (60, "glycerol", 0.466)
        name = "19 um, %.3f" % p["w"] if p["size"] else "60 um 0.466 or 31 um 0.454"
        out.append((f"behind De of Fig. 7, {name}", implied_yield(run, p["De"]), implied_yield(run, p["hi"])))
    for r in tab.fig10[tab.fig10.liquid == "glycerol"].itertuples():
        out.append((f"Fig. 10, {r.size_um} um, {r.binder_mL_per_mL:.3f}", r.Y_kPa, r.Y_bar_low))
    return out


def all_runs(tab, cfg=Config()):
    """The 25 formulations with coordinates, observed regime, growth rate and the verdict of the 1998 borders."""
    points = tab.named7()
    unnamed = [p for p in points if not p["size"]]
    relabel = dict(cfg.relabel)
    rows = []
    for (size, liquid), contents in RUNS.items():
        for w in contents:
            run = (size, liquid, w)
            series = tab.sizes(run)
            rate = [end_rate(*x) for x in series]
            p = next((q for q in points if (q["size"], q["liquid"]) == run[:2] and abs(q["w"] - w) < 1e-9), None)
            if p is None and run in ((31, "glycerol", 0.454), (60, "glycerol", 0.466)):
                p = unnamed[0 if size == 31 else 1]      # both rapid at s = 0.783; the order is arbitrary
            if p is not None:
                y, lo, hi = (implied_yield(run, p["De"]),) + (np.nan,) * 2
                regime = p["regime"]
            else:
                y, lo, hi = undrawn_yield(tab, run, cfg)
                regime = "undecided" if run == (19, "glycerol", 0.466) else "rapid" if min(rate) > 25 else "steady"
            regime = relabel.get(run, regime)
            s, de = coords(cfg, run, y)
            rows.append(dict(run=run, s=s, De=de, De_lo=coords(cfg, run, hi)[1], De_hi=coords(cfg, run, lo)[1],
                             drawn=p is not None, regime=regime, rate=rate, verdict=verdict(cfg, s, de, regime),
                             verdict_line=verdict(cfg, s, de, regime, line=True)))
    return rows


def verdict(cfg, s, de, regime, line=False):
    """'right', 'wrong' or 'undecided': rapid beyond the saturation border, else steady above and
    induction or nucleation below the border in De (nucleation there counts as right, as in the paper)."""
    if regime == "undecided":
        return "undecided"
    border = cfg.line[0] + cfg.line[1] * np.log10(de) if line else cfg.s_rapid
    region = "rapid" if s > border else "steady" if de > cfg.de_steady else "induction"
    return "right" if region == {"nucleation": "induction"}.get(regime, regime) else "wrong"


def drawn_wrong(tab, cut=None, line=None):
    """Points of Fig. 7 on the wrong side of the border of rapid growth, at one cut in s or on a line."""
    p = tab.named7()
    s, l = np.array([q["s"] for q in p]), np.log10([q["De"] for q in p])
    rapid = np.array([q["regime"] == "rapid" for q in p])
    border = cut if line is None else line[0] + line[1] * l
    return int(((s > border) != rapid).sum())


def glass_2001(tab, s_shift=0.0):
    """The four glass points of Fig. 13 of 2001 on the borders printed in 2001 (pp. 93, 94).

    Returns dicts with the run of 1998 behind the point, both drawn coordinates, the drawn De of 1998 and
    the region: 'undecided' for a saturation in the printed range 0.8 to 0.9 or St_def in 0.001 to 0.003.
    """
    named = {"nucleation": (19, "water", 0.441), "steady": (19, "water", 0.466), "rapid": (19, "water", 0.490),
             "induction": (19, "glycerol", 0.441)}               # binder contents inferred from the class
    de = {(p["size"], p["liquid"], p["w"]): p["De"] for p in tab.named7()}
    lo, hi = PRINTED["St_steady"]
    out = []
    for r in tab.fig13[tab.fig13.system.str.startswith("ballotini")].itertuples():
        s, run = r.s + s_shift, named[r.regime_drawn]
        region = ("nucleation" if s < 0.8 else "undecided" if s <= 0.9 or lo <= r.St_def <= hi
                  else "rapid" if s > 1 else "steady" if r.St_def > hi else "induction")
        out.append(dict(run=run, s=s, St_def=r.St_def, De_1998=de[run], observed=r.regime_drawn, region=region))
    return out


def crumb_scan(tab, border):
    """Marks of Fig. 8 above ``border``: (crumb, all), and crumb marks below it."""
    o, c = tab.fig8.rhoU2_over_sigma_t.to_numpy(), (tab.fig8.regime_drawn == "crumb").to_numpy()
    return int((c & (o > border)).sum()), int((o > border).sum()), int((c & (o <= border)).sum())


def study(tab, cfg=Config()):
    """Every number the page claims, for one configuration."""
    m, rs, rl = {}, PRINTED["rho_s"], PRINTED["rho_l"]
    # --- the recipe against the drawn points
    dev, ratio = [], []
    for p in tab.named7():
        size = p["size"] or 31
        run = (size, p["liquid"], p["w"] if p["size"] else 0.454)
        y = tab.y5(*run)
        dev.append(abs(coords(cfg, run, 100.0)[0] - p["s"]))
        if p["size"] and np.isfinite(y) and run not in ((31, "water", 0.417), (31, "water", 0.515), (31, "glycerol", 0.449), (31, "glycerol", 0.466)):
            ratio.append(coords(cfg, run, y)[1] / p["De"])
    m["s_dev_max"], m["De_ratio_min"], m["De_ratio_max"] = max(dev), min(ratio), max(ratio)
    u = cfg.speed_factor * omega_d(PRINTED["rpm"], PRINTED["D"])
    m["U_implied_min"], m["U_implied_max"] = u / np.sqrt(max(ratio)), u / np.sqrt(min(ratio))
    # --- the 25 runs on the map of 1998
    runs = all_runs(tab, cfg)
    drawn = [r for r in runs if r["drawn"]]
    for tag, rr in (("map25", runs), ("map16", drawn)):
        m[f"{tag}_right"] = sum(r["verdict"] == "right" for r in rr)
        m[f"{tag}_right_line"] = sum(r["verdict_line"] == "right" for r in rr)
    m["map25_wrong"] = sum(r["verdict"] == "wrong" for r in runs)
    m["undrawn_right"] = m["map25_right"] - m["map16_right"]
    m["undrawn_right_rapid"] = sum(r["verdict"] == "right" and r["regime"] == "rapid" and r["s"] >= 0.79 for r in runs if not r["drawn"])
    m["flips_reading"] = sum(abs(p["s"] - cfg.s_rapid) <= 0.0005 or (p["s"] < cfg.s_rapid and abs(p["De"] / cfg.de_steady - 1) <= 0.01)
                             for p in tab.named7())
    m["flips_porosity"] = sum(abs(r["s"] - cfg.s_rapid) <= r["s"] * PRINTED["eps_err"][r["run"][0]]
                              / (cfg.eps[r["run"][0]] * (1 - cfg.eps[r["run"][0]])) for r in runs)
    # --- the two glycerol runs and their controls with water
    g31, g60, w31, w60 = (tab.sizes(r) for r in (cfg.run_31g, cfg.run_60g, cfg.run_31w, cfg.run_60w))
    m["size_31g_max"] = max(x[1].max() for x in g31)
    m["size_31g_600"] = float(g31[0][1][0])
    m["revs_31g"] = float(g31[0][0][-1])
    beside = [x for w in cfg.runs_31 for x in tab.sizes((31, "glycerol", w))]
    m["size_31_3000"] = max(d[n <= 3000].max() for n, d in beside)
    m["revs_31_small"] = min(max([0.0, *n[d <= 5.0]]) for n, d in beside)
    n, d = beside[-1]
    m["revs_449_end"], m["size_449_end"] = float(n[-1]), float(d[-1])
    dup = [float(d[n == 600][0]) for n, d in w31]
    m["dup_31w_low"], m["dup_31w_high"] = min(dup), max(dup)
    m["size_60g_900"], m["size_60w_900"] = float(g60[0][1][-1]), float(w60[0][1][-1])
    m["revs_60g"] = float(g60[0][0][-1])
    m["size_31w_least"] = min(x[1][-1] for x in w31)
    y31, y60 = tab.y5(*cfg.run_31g), tab.y5(31, cfg.y60g_liquid, 0.441)
    m["s_31g"], de_31g = coords(cfg, cfg.run_31g, y31)
    m["s_60g"], de_60g = coords(cfg, cfg.run_60g, y60)
    place = {r["run"]: (r["s"], r["De"]) for r in runs}
    four = [(m["s_60g"], de_60g)] + [place[31, "glycerol", w] for w in cfg.runs_31]
    m["four_in_induction"] = sum(s < cfg.s_rapid and de < cfg.de_steady for s, de in four)
    for tag, (size, _, w) in (("60g", cfg.run_60g), ("31g", cfg.run_31g)):
        m[f"eps_drop_{tag}"] = cfg.eps[size] - w / (w + cfg.s_rapid)      # porosity at which s reaches the border
    src = glycerol_yields(tab) if cfg.y60g_liquid == "glycerol" else [("water", y60, y60)]
    m["De_60g_low"] = coords(cfg, cfg.run_60g, max(v for _, v, _ in src))[1]
    m["De_60g_high"] = coords(cfg, cfg.run_60g, min(v for _, v, _ in src))[1]
    m["De_60g_bar"] = coords(cfg, cfg.run_60g, np.nanmin([b for *_, b in src]))[1]
    m["De_60g_bar_0391"] = coords(cfg, cfg.run_60g, tab.y5(31, "glycerol", 0.391, "Y_bar_low"))[1]
    m["Y_needed_60g"] = coords(cfg, cfg.run_60g, 1.0)[1] / cfg.de_steady
    m["Y_margin_60g"] = tab.y10(60, "glycerol", 0.490, "Y_bar_low") * cfg.y60_bar_factor / m["Y_needed_60g"]
    m["De_60w_low"], m["De_60w_high"] = (coords(cfg, cfg.run_60w, y)[1] for y in undrawn_yield(tab, (60, "water", 0.441), cfg)[:0:-1])
    # --- the measured yield stress of 60 um glass
    y = {(d, l): tab.y10(d, l, 0.490 if d == 60 else cfg.pellet_31) * (cfg.y60_factor if d == 60 else 1) * cfg.fig10_factor
         for d in (31, 60) for l in ("glycerol", "water")}
    y[60, "water"] *= cfg.y60w_factor
    m["Y_60g_490"], m["Y_31g_490"], m["Y_60w_490"] = y[60, "glycerol"], y[31, "glycerol"], y[60, "water"]
    m["Y_ratio_60_31_glycerol"] = y[60, "glycerol"] / y[31, "glycerol"]
    m["Y_ratio_glycerol_water_60"] = y[60, "glycerol"] / y[60, "water"]
    both = [(tab.y10(d, l, w) / tab.y5(d, l, w)) for d, l, w in ((31, "glycerol", 0.441), (31, "glycerol", 0.490), (31, "water", 0.441),
            (31, "water", 0.490), (19, "water", 0.441), (19, "water", 0.490))]
    dev10 = np.sort(abs(np.array(both) * cfg.fig10_factor - 1))
    m["fig10_agree"] = int((dev10 <= 0.05).sum())
    m["fig10_dev_worst"], m["fig10_dev_second"] = dev10[-1], dev10[-2]
    # --- growth over particle size (2001, Eq. 5)
    r31, r60 = end_rate(*g31[0]), end_rate(*g60[0])
    n, d = g60[0]
    m["rate_60g"], m["rate_60g_first"] = r60, 1e3 * (d[-1] - d[0]) / (n[-1] - n[0])
    m["rate_ratio"], m["G_ratio"] = r60 / r31, (r60 / 60) / (r31 / cfg.size_31)
    at900 = (np.interp(900, *g31[0]) - START_MM) / 0.9
    m["rate_ratio_900"], m["G_ratio_900"] = r60 / at900, (r60 / 60) / (at900 / cfg.size_31)
    m["G_31g"], m["G_60g"] = r31 / cfg.size_31, r60 / 60
    e = 0.3 / 0.9                                          # reading error of a size over 900 revolutions
    m["G_ratio_900_low"] = ((r60 - e) / 60) / ((at900 + e) / cfg.size_31)
    # --- equal powder, equal binder content, another liquid
    reg = {r["run"]: r["regime"] for r in runs}
    pairs = [(k[0], w, reg[k[0], "water", w], reg[k[0], "glycerol", w]) for k, ws in RUNS.items() if k[1] == "water"
             for w in ws if (k[0], "glycerol", w) in reg]
    m["pairs"] = len(pairs)
    m["pairs_same"] = sum(a == b for *_, a, b in pairs)
    m["pairs_same_rapid"] = sum(a == b and place[k, "water", w][0] > cfg.s_rapid for k, w, a, b in pairs)
    delayed = [r for r in runs if r["run"][1] == "glycerol" and r["s"] < cfg.s_rapid and r["regime"] in ("nucleation", "induction")]
    m["glycerol_delayed"] = len(delayed)
    m["glycerol_low_s"] = sum(r["run"][1] == "glycerol" and r["s"] < cfg.s_rapid and r["regime"] != "undecided" for r in runs)
    # --- the coordinates of 2001
    k = cfg.stokes_speed ** 2 / cfg.stokes_two
    m["De_over_St"] = 1 / k
    m["St_border"] = PRINTED["De_steady"] * k
    steady = [p["De"] for p in tab.named7() if p["regime"] == "steady"]
    slow = [p["De"] for p in tab.named7() if p["regime"] in ("induction", "nucleation") and p["De"] < PRINTED["De_steady"]]
    induction = [p["De"] for p in tab.named7() if p["regime"] == "induction"]
    m["St_nucleation_max"] = max(p["De"] for p in tab.named7() if p["regime"] == "nucleation") * k
    m["St_steady_min"], m["St_induction_max"] = min(steady) * k, max(induction) * k
    m["mix_steady_lost"] = sum(d * k < cfg.de_steady for d in steady)
    m["mix_steady_total"], m["mix_slow_total"] = len(steady), len(slow)
    m["mix_slow_as_steady"] = sum(d * cfg.de_factor * cfg.speed_factor ** 2 > PRINTED["St_steady"][1] for d in slow)
    # Fig. 13 of 2001: 19 um glass, with the porosity implied by the drawn saturation
    q, eps13 = [], []
    f = tab.fig13
    glass = glass_2001(tab, cfg.s13_shift)
    m["glass2001_undecided"] = sum(p["region"] == "undecided" for p in glass)
    for p in glass:
        (_, liquid, w), st = p["run"], p["St_def"]
        yk = tab.y5(19, "water", w) if liquid == "water" else tab.y10(19, "glycerol", w)
        e13 = w / (w + p["s"])
        eps13.append(e13)
        rho = granule_density(w * rl[liquid] / rs, e13, rs)
        q.append(rho * (cfg.stokes_speed * omega_d(30, 0.30)) ** 2 / (cfg.stokes_two * yk * 1e3) / st)
    m["fig13_glass_ratio_min"], m["fig13_glass_ratio_max"] = min(q), max(q)
    m["fig13_eps_min"], m["fig13_eps_max"] = min(eps13), max(eps13)
    # drawn St_def of the other two powders over that of the printed definition, speeds, stresses and porosities
    over = []
    for name, (rho_solid, d, rpm, ys) in DRUMS_2001.items():
        v, (ws, es) = cfg.stokes_speed * omega_d(rpm, d), GRANULES_2001[name]
        for st in f[f.system == name].St_def:
            over += [st * cfg.stokes_two * yy / (v ** 2 * granule_density(wb, e, rho_solid * cfg.solid_density_factor))
                     for yy, wb in zip(ys, ws) for e in es]
    m["fig13_over_min"], m["fig13_over_max"] = min(over), max(over)
    halved = f.St_def * np.where(f.system.isin(list(DRUMS_2001)), cfg.drawn_factor, 1.0)
    m["St_halved_induction_max"] = halved[f.regime_drawn == "induction"].max()
    m["St_halved_steady_min"] = halved[f.regime_drawn == "steady"].min()
    # --- the crumb border on literature data (Fig. 8)
    m["crumb_above"], m["marks_above"], _ = crumb_scan(tab, cfg.de_crumb)
    # --- what De means for a cylinder (Eq. 5)
    m["area_steady"], m["area_crumb"] = (area_growth(d, cfg.eq5_two) for d in (0.02, 0.2))
    return m


# ---------------------------------------------------------------- the independent check table
def _line_statistics(s, l, rapid):
    """Best margin of a straight border s = a + b l, and the fewest points it leaves on the wrong side."""
    slopes = [(s[i] - s[j]) / (l[i] - l[j]) for i, j in combinations(range(len(s)), 2) if l[i] != l[j]]
    margin = max((min((s - b * l)[rapid]) - max((s - b * l)[~rapid])) / 2 for b in slopes)
    few = len(s)
    for b in slopes:
        for b1 in (b - 1e-7, b + 1e-7):
            t = s - b1 * l
            few = min(few, min(int(((t > c) != rapid).sum()) for c in np.r_[t - 1e-12, t + 1e-12]))
    return margin, few


def check_rows(tab):
    """The page's value for every row of ``data/check_values.csv``."""
    c, rs, rl, eps = Config(), PRINTED["rho_s"], PRINTED["rho_l"], PRINTED["eps_wet"]
    rows, L = {}, {"water": "w", "glycerol": "g"}
    u = omega_d(30, 0.30)
    rows |= {"U_omegaD": u, "U_rim": u / 2, "U_ND": u / (2 * np.pi)}
    pts = tab.named7()
    n25 = sum(map(len, RUNS.values()))
    rows |= {"formulations_fig6": n25, "points_fig7": len(pts), "not_drawn": n25 - len(pts)}
    for (d, liq), ws in RUNS.items():
        for w in ws:
            rows[f"s_{d}um_{L[liq]}_{w:.3f}"] = coords(c, (d, liq, w), 1.0)[0]

    def sat(wv, e):
        return saturation(wv / rs, e, rs, 1.0)               # unit liquid density: volumes
    named = [p for p in pts if p["size"]]

    def devs(table):
        return np.sort([abs(sat(p["w"], table[p["size"]]) - p["s"]) for p in named])
    rows |= {"s_dev_max_wet": devs(eps)[-1], "s_dev_second_wet": devs(eps)[-2]}
    pel = dict.fromkeys(eps, PRINTED["eps_pellet"])
    rows |= {"s_dev_rms_dry": np.sqrt((devs(PRINTED["eps_dry"]) ** 2).mean()), "s_dev_rms_pellet": np.sqrt((devs(pel) ** 2).mean())}
    symbols = [(31, "water", 0.441), (31, "water", 0.466), (19, "water", 0.441), (19, "water", 0.466), (19, "water", 0.490),
               (31, "glycerol", 0.417), (31, "glycerol", 0.441)]
    curves = [(31, "water", 0.417), (31, "water", 0.515), (31, "glycerol", 0.449), (31, "glycerol", 0.466)]
    at = {(p["size"], p["liquid"], p["w"]): p for p in named}
    base = np.array([coords(c, r, tab.y5(*r))[1] / at[r]["De"] for r in symbols])

    def gm(x):
        return float(np.exp(np.log(x).mean()))
    ui = u / np.sqrt(base)
    rows |= {"De_ratio_geomean_7": gm(base), "De_ratio_min_7": base.min(), "De_ratio_max_7": base.max(),
             "U_implied_geomean": gm(ui), "U_implied_min": ui.min(), "U_implied_max": ui.max()}
    dry = np.array([coords(Config(wet=False), r, tab.y5(*r))[1] / at[r]["De"] for r in symbols])
    d41 = np.array([coords(Config(eps=pel), r, tab.y5(*r))[1] / at[r]["De"] for r in symbols])
    rows |= {"De_ratio_geomean_rim": gm(base / 4), "De_ratio_geomean_ND": gm(base / (2 * np.pi) ** 2), "De_ratio_geomean_half": gm(base / 2),
             "De_ratio_geomean_dry_density": gm(dry), "De_ratio_geomean_density_at_41": gm(d41)}
    for r in symbols:
        rows[f"De_{r[0]}um_{L[r[1]]}_{r[2]:.3f}"] = coords(c, r, tab.y5(*r))[1]
    f5c = tab.fig5[tab.fig5.kind == "drawn curve"]
    for r in curves:
        yc = float(f5c[(f5c.liquid == r[1]) & np.isclose(f5c.binder_mL_per_mL, r[2])].Y_kPa.iloc[0])
        rows[f"De_{r[0]}um_{L[r[1]]}_{r[2]:.3f}"] = coords(c, r, yc)[1]
    rows |= {"Y_implied_31g_0.466_kPa": implied_yield((31, "glycerol", 0.466), at[31, "glycerol", 0.466]["De"]),
             "Y_implied_60w_0.490_kPa": implied_yield((60, "water", 0.490), at[60, "water", 0.490]["De"])}
    st = np.array([p["De"] for p in pts if p["regime"] == "steady"])
    ind = max(p["De"] for p in pts if p["regime"] == "induction")
    rows |= {"steady_De_min": st.min(), "steady_De_max": st.max(), "steady_runs": len(st), "steady_below_0.02_with_rim_speed": (st / 4 < 0.02).sum(),
             "steady_De_max_rim": st.max() / 4, "De_max_induction": ind, "induction_steady_gap": st.min() / ind}
    for d, e in eps.items():
        w78 = 0.78 / sat(1, e)
        rows |= {f"s_factor_pellet_{d}um": sat(1, 0.41) / sat(1, e), f"ds_per_0.01_{d}um": sat(w78, e - 0.005) - sat(w78, e + 0.005),
                 f"ds_table1_err_{d}um": w78 / e ** 2 * PRINTED["eps_err"][d], f"border_0.78_at_41_{d}um": 0.78 * sat(1, 0.41) / sat(1, e)}
    rows["eps_shift_for_0.1_in_s_31um"] = 1 / (1 + sat(1, 0.367) * 0.68 / 0.78) - 0.367
    rows |= {"s_gap_induction_rapid": sat(0.454, 0.367) - sat(0.449, 0.367),
             "eps_gap_induction_rapid": 1 / (1 + sat(1, 0.367) * 0.449 / 0.454) - 0.367}
    g60 = (60, "glycerol", 0.441)
    implied = [round(implied_yield((p["size"] or 31, "glycerol", p["w"] if p["size"] else 0.454), p["De"]), 1) for p in pts if p["liquid"] == "glycerol"]
    rows["Y_needed_60g_0.441_kPa"] = implied_yield(g60, 0.02)
    for name, yk in (("31um_symbol", tab.y5(31, "glycerol", 0.441)), ("31um_bar_low", tab.y5(31, "glycerol", 0.441, "Y_bar_low")),
                     ("lowest_drawn_glycerol", min(implied)), ("highest_drawn_glycerol", max(implied))):
        rows[f"De_60g_0.441_{name}"] = coords(c, g60, yk)[1]
    rev, mm = tab.sizes(g60)[0]
    rows |= {"rate_60g_0.441_end": end_rate(rev, mm), "rate_31g_0.441_end": end_rate(*tab.sizes((31, "glycerol", 0.441))[0]),
             "rate_60w_0.441_end": end_rate(*tab.sizes((60, "water", 0.441))[0])}
    t, y = np.r_[0, rev], np.r_[START_MM, mm]
    rows["rate_60g_0.441_lsq"] = 1e3 * ((t - t.mean()) * (y - y.mean())).sum() / ((t - t.mean()) ** 2).sum()
    s, l = np.array([p["s"] for p in pts]), np.log10([p["De"] for p in pts])
    rapid = np.array([p["regime"] == "rapid" for p in pts])
    margin, few = _line_statistics(s, l, rapid)
    a, b = DRAWN_LINE
    rows |= {"fig7_wrong_drawn_line": drawn_wrong(tab, line=DRAWN_LINE), "fig7_wrong_s0.78": drawn_wrong(tab, 0.78),
             "fig7_best_line_margin": margin, "fig7_fewest_wrong_any_line": few}
    for name, r in (("31w_0.466", (31, "water", 0.466)), ("19w_0.490", (19, "water", 0.490))):
        rows[f"fig7_margin_{name}"] = at[r]["s"] - a - b * np.log10(at[r]["De"])
    wv = np.array([p["w"] if p["size"] else 0.454 for p in pts])
    gly = np.array([p["liquid"] == "glycerol" for p in pts])
    rows |= {"fig7_right_liquid_and_binder": ((wv > np.where(gly, 0.4515, 0.478)) == rapid).sum(),
             "fig7_fewest_wrong_binder_alone": min(((wv > x) != rapid).sum() for x in np.r_[wv - 1e-4, wv + 1e-4]),
             "De_max_glycerol": max(p["De"] for p in pts if p["liquid"] == "glycerol"),
             "De_min_water": min(p["De"] for p in pts if p["liquid"] == "water")}
    for tag, f in (("", tab.fig8), ("_clear", tab.fig8[tab.fig8.overlapping == 0])):
        o, cr = f.rhoU2_over_sigma_t.to_numpy(), (f.regime_drawn == "crumb").to_numpy()
        above = o > 0.2
        rows |= {"fig8_marks" + tag: len(f), "fig8_crumb" + tag: cr.sum(), "fig8_above_0.2" + tag: above.sum(),
                 "fig8_above_0.2_not_crumb" + tag: (above & ~cr).sum(), "fig8_wrong_0.2" + tag: (above != cr).sum(),
                 "fig8_wrong_line_0.267" + tag: ((o > 0.267) != cr).sum(), "fig8_crumb_min" + tag: o[cr].min(), "fig8_not_crumb_max" + tag: o[~cr].max(),
                 "fig8_fewest_wrong_crumb" + tag: min(((o > x) != cr).sum() for x in np.r_[o * 0.9999, o * 1.0001])}
        g = f[f.regime_drawn.isin(["steady", "rapid"])]
        sg, rg, lg = g.s_max.to_numpy(), (g.regime_drawn == "rapid").to_numpy(), np.log10(g.rhoU2_over_sigma_t.to_numpy())
        rows |= {"fig8_steady_and_rapid" + tag: len(g), "fig8_rapid" + tag: rg.sum(),
                 "fig8_wrong_rapid_line" + tag: ((sg > 1.0045 - 0.0634 * lg) != rg).sum(),
                 "fig8_fewest_wrong_rapid_s" + tag: min(((sg > x) != rg).sum() for x in np.r_[sg - 0.005, sg + 0.005])}
    for e0 in (0.35, 0.367, 0.40, 0.45):
        rows[f"eps_shift_fig8_to_fig7_from_{e0:g}"] = 1 / (1 + 0.75 * sat(1, e0)) - e0
    for de in (0.02, 0.005, 0.2):
        rows[f"area_growth_De_{de:g}"] = area_growth(de)
    return {k: float(v) for k, v in rows.items()}
