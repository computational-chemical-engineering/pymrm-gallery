# Catalog C — Adjacent unit operations and neighbouring fields

Section J of the taxonomy. These are not reactors, but they are (a) modelled
with the *same* pymrm structures, (b) heavily cited, and (c) where a large
population of potential gallery users actually works. Including them roughly
doubles the gallery's audience for maybe 30% more effort, because most reuse
`S4`/`S5`/`S11` machinery already built for reactors.

Legend: **S** = structure code, **T** = tier, **P** = build priority.

Entries added on 2026-12-13 continue each subsection's numbering (and open H2, I2, J7 and J8); their verified references and selection notes are in [`catalog-extension-2026-12.yaml`](catalog-extension-2026-12.yaml).

---

## J1 — Adsorption, chromatography, PSA

| ID | Model | Canonical reference | Predicts | S | T | P |
|---|---|---|---|---|---|---|
| J1.1 | Langmuir isotherm | Langmuir, *JACS* 40 (1918) | Monolayer equilibrium | S1 | T0 | P1 |
| J1.2 | Freundlich / Sips / Tóth / Dubinin | — | Heterogeneous-surface isotherms | S1 | T0 | P1 |
| J1.3 | BET | Brunauer, Emmett & Teller (1938) | Multilayer, surface area | S1 | T0 | P1 |
| J1.4 | IAST | Myers & Prausnitz, *AIChE J* 11 (1965) | Mixture equilibrium from pure isotherms | S10 | T0 | **P1** |
| J1.5 | Glueckauf LDF | *Trans. Faraday Soc.* 51 (1955) | Lumped intraparticle rate (15D/R²) | S4 | T0 | **P1** |
| J1.6 | Thomas / Bohart–Adams / Yoon–Nelson | (1944); (1920) | Analytical breakthrough curves | S4 | T0 | P1 |
| J1.7 | Rosen solution | *J. Chem. Phys.* 20 (1952) | Breakthrough with solid diffusion in spheres | S4 | T0 | P2 |
| J1.8 | General rate model | Guiochon; Gu; von Lieres & Andersson, *Computers & Chemical Engineering* 34 (2010) | Full film + pore + surface resolution | S4+S8 | T1 | **P1** |
| J1.9 | Equilibrium theory / shock–wave | Rhee, Aris & Amundson | Front sharpening, wave interactions | S5 | T0 | P2 |
| J1.10 | van Deemter plate height | van Deemter, Zuiderweg & Klinkenberg, *Chem. Eng. Sci.* 5 (1956) | HETP vs velocity, A/B/C terms | S4 | T0 | **P1** |
| J1.11 | Skarstrom PSA cycle | (1960) | Cyclic steady state, purity/recovery | S4+S7 | T0 | P2 |
| J1.12 | Purge of a thermal-swing adsorber | Ruthven (1984), after J. Chao's thesis (1981) | Purge-to-feed ratio versus desorption temperature | S4+S7 | T1 | P2 |
| J1.13 | SMB triangle theory | Storti, Mazzotti, Morbidelli (1993) | Operating region for complete separation | S5+S7 | T1 | P2 |
| J1.14 | Zeolite micropore diffusion | Kärger & Ruthven | Loading-dependent D, single-file | S9 | T1 | P2 |
| J1.15 | CO2 direct air capture sorbent bed | Stampi-Bombelli et al., *Adsorption* 26 (2020) | Cyclic capture under dilute feed | S4 | T3 | P2 |
| J1.16 | Four-step VSA for post-combustion CO2 on 13X | Haghpanah et al., *Industrial & Engineering Chemistry Research* 52 (2013) | CO2 purity, recovery and energy per cycle | S4+S5+S7+S10 | T1 | P1 |
| J1.17 | CO2 on amine-functionalised silica: kinetics and breakthrough | Serna-Guerrero & Sayari, *Chemical Engineering Journal* 161 (2010) | Uptake curves and breakthrough | S1+S4 | T1 | P1 |
| J1.18 | Hydrogen purification PSA, layered beds | Lopes et al., *Chemical Engineering Science* 66 (2011) | Multicomponent roll-up breakthrough and H2 purity | S4+S5+S7 | T1 | P1 |
| J1.19 | Steric mass-action ion exchange (Brooks-Cramer) | Brooks & Cramer, *AIChE Journal* 38 (1992) | Protein displacement profiles and salt gradients | S4+S5+S10 | T1 | P1 |
| J1.20 | Non-isothermal CO2/N2 breakthrough on 13X | Wilkins & Rajendran, *Adsorption* 25 (2019) | Breakthrough and temperature histories | S4+S5+S7 | T2 | P1 |
| J1.21 | CO2/H2 adsorption on activated carbon, pre-combustion PSA | Casas et al., *Adsorption* 18 (2012) | High-pressure breakthrough and temperature profiles | S4+S5+S7 | T2 | P1 |
| J1.22 | Protein A capture of IgG | Perez-Almodovar & Carta, *Journal of Chromatography A* 1216 (2009) | Uptake curves and column breakthrough | S4+S8+S12 | T2 | P1 |
| J1.23 | DAC on an amine resin column (Elfving-Sainio) | Elfving & Sainio, *Chemical Engineering Science* 246 (2021) | Breakthrough versus humidity | S4+S5 | T3 | P1 |
| J1.24 | TVSA desorption for DAC on amine cellulose | Wurzbacher et al., *Chemical Engineering Journal* 283 (2016) | Desorbed CO2 and temperature in desorption | S4+S7 | T2 | P2 |
| J1.25 | Ammonia synthesis loop with absorbent separation | Malmali et al., *Industrial & Engineering Chemistry Research* 55 (2016) | Production rate versus recycle and pressure | S1+S2 | T3 | P2 |
| J1.26 | Equilibrium-theory TSA, step-isotherm adsorbents | Joss et al., *Industrial & Engineering Chemistry Research* 54 (2015) | Purity, recovery and duty versus regeneration T | S4+S5+S10 | T2 | P2 |
| J1.27 | Ligand-assisted displacement chromatography of rare earths | Ding et al., *Green Chemistry* 22 (2020) | Isotachic displacement train | S4+S5+S10 | T3 | P2 |
| J1.28 | Continuous multi-column Protein A capture | Baur et al., *Biotechnology Journal* 11 (2016) | Productivity versus capacity utilisation | S4+S7 | T3 | P2 |
| J1.29 | Lithium recovery from brine on Li-Al LDH columns | Paranthaman et al., *Environmental Science & Technology* 51 (2017) | Li loading and elution curves | S4 | T3 | P3 |
| J1.30 | Moving-bed TSA for CO2 capture | Mondino et al., *International Journal of Greenhouse Gas Control* 85 (2019) | Capture rate and specific heat duty | S7+S10 | T3 | P3 |
| J1.31 | Post-combustion capture benchmark across technologies | Zanco et al., *ACS Engineering Au* 1 (2021) | Specific energy per technology versus capture rate | S4+S7 | T3 | P3 |
| J1.32 | DAC benchmark: sorbent TVSA versus KOH contactor | Sabatino et al., *Joule* 5 (2021) | Energy and productivity per technology | S4+S7 | T3 | P3 |

**Gallery angle for J1.** J1.5+J1.6+J1.8 form a natural triptych: analytical
breakthrough → LDF → full general rate model, all on the *same* breakthrough
dataset, showing exactly what each simplification costs. This is one of the
cleanest "ladder" stories in the catalog and reuses D1's structure.

## J2 — Crystallisation, particulate processes, population balances

| ID | Model | Canonical reference | Predicts | S | T | P |
|---|---|---|---|---|---|---|
| J2.1 | Population balance equation | Hulburt & Katz, *Chem. Eng. Sci.* 19 (1964); Ramkrishna (2000) | Number density evolution | S11 | T0 | **P1** |
| J2.2 | MSMPR steady-state CSD | Randolph & Larson (1971, 1988) | Exponential CSD, growth/nucleation from slope | S11 | T0 | **P1** |
| J2.3 | Nucleation order from the metastable zone width | Nývlt, *J. Crystal Growth* 3-4 (1968) | Slope of log cooling rate against log maximum undercooling | S1 | T0 | P1 |
| J2.4 | Kumar–Ramkrishna fixed pivot / cell average | *Chem. Eng. Sci.* 51 (1996) | Conservative PBE discretisation | S11 | T1 | P2 |
| J2.5 | QMOM / DQMOM | McGraw (1997); Marchisio & Fox (2005) | Moment closure for PBE | S1 | T1 | P2 |
| J2.6 | Smoluchowski aggregation | (1917) | Coagulation kernel dynamics | S11 | T0 | P1 |
| J2.7 | Coulaloglou–Tavlarides | *Chem. Eng. Sci.* 32 (1977) | Drop breakage/coalescence in stirred tanks | S11 | T0 | P2 |
| J2.8 | Luo–Svendsen breakup | *AIChE J* 42 (1996) | Bubble/drop breakup kernel | S11 | T1 | P2 |
| J2.9 | Prince–Blanch coalescence | *AIChE J* 36 (1990) | Coalescence kernel | S11 | T1 | P2 |
| J2.10 | Granulation / Iveson–Litster regime map | *Powder Technol.* (1998) | Growth regimes | S11 | T2 | P3 |
| J2.11 | Attrition / breakage in beds | — | Fines generation | S11 | T2 | P3 |
| J2.12 | High-resolution FV algorithms for multidimensional PBEs | Gunawan et al., *AIChE Journal* 50 (2004) | Size distributions with analytical test cases | S11+S5 | T1 | P1 |
| J2.13 | Paracetamol cooling-antisolvent crystallisation | Nagy et al., *Journal of Process Control* 18 (2008) | CSD and supersaturation trajectories | S11+S1 | T2 | P1 |
| J2.14 | Multistage MSMPR cascade for an API | Su et al., *Chemical Engineering and Processing - Process Intensification* 89 (2015) | Start-up dynamics and product CSD | S11+S1+S7 | T2 | P2 |
| J2.15 | Plug-flow antisolvent crystalliser | Alvarez & Myerson, *Crystal Growth & Design* 10 (2010) | Outlet CSD versus antisolvent addition | S11+S5+S6 | T3 | P2 |

**Note on S11.** A population balance with a growth term is mathematically a
convection equation along an internal coordinate. That means pymrm's TVD
machinery (`interp_cntr_to_stagg_tvd`) applies *directly* — size is just another
axis. This is an under-exploited fit and worth making explicit, because sharp
CSD fronts are exactly where naive PBE discretisations smear.

## J3 — Electrochemical reactors and devices

| ID | Model | Canonical reference | Predicts | S | T | P |
|---|---|---|---|---|---|---|
| J3.1 | Butler–Volmer / Tafel | — | Charge-transfer kinetics | S1 | T0 | P1 |
| J3.2 | Nernst–Planck + electroneutrality | Newman & Thomas-Alyea, *Electrochemical Systems* | Ion transport with migration | S10 | T0 | **P1** |
| J3.3 | Porous electrode theory | Newman & Tobias, *JES* 109 (1962) | Distributed reaction in electrodes | S3+S10 | T0 | **P1** |
| J3.4 | **Doyle–Fuller–Newman (P2D)** | Doyle, Fuller & Newman, *JES* 140:1526 (1993) | Li-ion cell voltage/concentration | S8+S10 | T1 | **P1** |
| J3.5 | Single Particle Model / SPMe | Various reductions of J3.4 | Fast approximation, comparison page | S3 | T1 | P1 |
| J3.6 | Springer–Zawodzinski–Gottesfeld | *JES* 138 (1991) | PEM fuel cell membrane/water | S3+S10 | T1 | P1 |
| J3.7 | Bernardi–Verbrugge | *AIChE J* 37 (1991) / *JES* (1992) | PEFC transport | S3+S10 | T1 | P2 |
| J3.8 | SOFC electrochemical model | Achenbach (1994); Costamagna | Polarisation, thermal coupling | S6+S10 | T1 | P2 |
| J3.9 | Water electrolyser (PEM/alkaline) | Marangio et al.; Carmo review | Polarisation curve, efficiency | S3+S10 | T2 | P1 |
| J3.10 | Redox flow battery | Shah et al., *Electrochim. Acta* 53 (2008) | Cell + tank dynamics | S4+S6+S7+S10 | T2 | P2 |
| J3.11 | CO2 electroreduction to CO in a gas-diffusion electrode | Weng, Bell & Weber, *PCCP* 20 (2018) | CO current against potential, local pH, buffer supply | S3+S10+S7 | T3 | P2 |
| J3.12 | Electrodialysis / capacitive deionisation | Biesheuvel et al., *Journal of Colloid and Interface Science* 360 (2011) | Desalination performance | S10 | T3 | P3 |
| J3.13 | Alkaline electrolyser model (Ulleberg) | Ulleberg, *International Journal of Hydrogen Energy* 28 (2003) | Polarisation, Faraday efficiency and stack temperature | S1 | T1 | P1 |
| J3.14 | PEM electrolyser model with validation (Garcia-Valverde) | Garcia-Valverde et al., *International Journal of Hydrogen Energy* 37 (2012) | U-I curves and stack temperature | S1+S10 | T1 | P1 |
| J3.15 | Pressurised PEM electrolysis gas crossover | Schalenbach et al., *International Journal of Hydrogen Energy* 38 (2013) | H2 in O2 and efficiency versus pressure | S3 | T1 | P1 |
| J3.16 | PEMFC cathode catalyst layer (Eikerling-Kornyshev) | Eikerling & Kornyshev, *Journal of Electroanalytical Chemistry* 453 (1998) | Polarisation curve and reaction penetration depth | S3+S10 | T1 | P1 |
| J3.17 | DFN with a measured parameter set, LG M50 | Chen et al., *Journal of The Electrochemical Society* 167 (2020) | Discharge voltage at several C-rates | S8+S10+S3 | T1 | P1 |
| J3.18 | SEI growth and capacity fade | Pinson & Bazant, *Journal of The Electrochemical Society* 160 (2013) | Capacity fade versus time and cycles | S3+S12+S1 | T1 | P1 |
| J3.19 | Li-ion thermal runaway, oven test | Hatchard et al., *Journal of The Electrochemical Society* 148 (2001) | Cell temperature in oven tests | S1+S4 | T1 | P1 |
| J3.20 | LiPF6 electrolyte transport properties and the pulse length | Landesfeind & Gasteiger, *Journal of The Electrochemical Society* 166 (2019) | Transference number reported by a 15 min pulse in a lithium cell | S4 | T1 | P1 |
| J3.21 | Vanadium flow battery capacity loss by crossover | Tang et al., *Journal of Power Sources* 196 (2011) | Capacity versus cycle number | S1 | T1 | P1 |
| J3.22 | Planar CO2 electroreduction boundary layer | Gupta et al., *Journal of Applied Electrochemistry* 36 (2006) | Surface pH and CO2 against current density and in a current pulse | S3+S4 | T1 | P1 |
| J3.23 | CO2 reduction gas-diffusion electrode (Burdyny-Smith) | Burdyny & Smith, *Energy & Environmental Science* 12 (2019) | Local pH and CO2 in the catalyst layer | S3+S10 | T2 | P1 |
| J3.24 | Pseudo-2D sodium-ion cell (Chayambuka) | Chayambuka et al., *Electrochimica Acta* 404 (2022) | Discharge curves at several rates | S8+S10 | T3 | P1 |
| J3.25 | Organic redox flow cell, 0-D cycling model | Modak & Kwabi, *Journal of The Electrochemical Society* 168 (2021) | Capacity retention under cycling | S1+S10 | T3 | P1 |
| J3.26 | 1-D solid oxide steam electrolysis cell | Udagawa et al., *Journal of Power Sources* 166 (2007) | Cell voltage and temperature along the channel | S2+S7+S9+S10 | T1 | P2 |
| J3.27 | SOFC MEA with elementary chemistry and dusty gas | Zhu et al., *Journal of The Electrochemical Society* 152 (2005) | Polarisation and anode species profiles | S3+S9+S10 | T1 | P2 |
| J3.28 | IT-SOFC with direct internal reforming | Aguiar et al., *Journal of Power Sources* 138 (2004) | Temperature and current density profiles | S2+S7+S10 | T1 | P2 |
| J3.29 | Lithium plating and the ageing knee | Yang et al., *Journal of Power Sources* 360 (2017) | Capacity fade with the nonlinear knee | S8+S10+S1 | T1 | P2 |
| J3.30 | Battery heat generation, thermal-electrochemical coupling | Bernardi et al., *Journal of The Electrochemical Society* 132 (1985) | Cell temperature during discharge | S1+S8+S10 | T1 | P2 |
| J3.31 | LiFePO4 electrode, shrinking-core discharge | Srinivasan & Newman, *Journal of The Electrochemical Society* 151 (2004) | Discharge curves at several rates | S12+S8+S10 | T1 | P2 |
| J3.32 | Capacitive charging and desalination by porous electrodes | Biesheuvel & Bazant, *Physical Review E* 81 (2010) | Salt and potential profiles in charging | S4+S10 | T1 | P2 |
| J3.33 | 1-D two-phase PEM electrolyser MEA | Garcia-Salaberri, *Journal of Power Sources* 521 (2022) | Saturation, membrane hydration and polarisation | S3+S7+S10 | T2 | P2 |
| J3.34 | Alkaline electrolyser process model with gas impurity | Haug et al., *International Journal of Hydrogen Energy* 42 (2017) | H2 in O2 versus current density | S1+S7 | T2 | P2 |
| J3.35 | Flow-through porous electrode mass transfer | Milshtein et al., *Journal of The Electrochemical Society* 164 (2017) | Limiting current and Sherwood correlation | S3+S4+S5 | T2 | P2 |
| J3.36 | All-solid-state thin-film Li-ion battery | Danilov et al., *Journal of The Electrochemical Society* 158 (2011) | Voltage loss of the solid electrolyte and its recombination constant | S4+S10 | T2 | P2 |
| J3.37 | Lithium-sulfur cell, polysulfide model | Kumaresan et al., *Journal of The Electrochemical Society* 155 (2008) | Two-plateau discharge curve and shuttle | S1+S10+S8 | T2 | P2 |
| J3.38 | Full-cell 1-D CO2 electrolyser with buffer layer | Delacourt et al., *Journal of The Electrochemical Society* 155 (2008) | Cell voltage breakdown and product currents | S7+S10+S3 | T2 | P2 |
| J3.39 | Reverse electrodialysis stack with brines | Tedesco et al., *Chemical Engineering Research and Design* 93 (2015) | Power density versus flow and concentration | S2+S10 | T2 | P2 |
| J3.40 | Transient vanadium flow battery with membrane crossover | Knehr et al., *Journal of The Electrochemical Society* 159 (2012) | Vanadium crossover and water transport | S4+S7+S10 | T2 | P2 |
| J3.41 | 2-D co-electrolysis SOEC (H2O + CO2) | Ni, *International Journal of Hydrogen Energy* 37 (2012) | Current density, temperature and outlet syngas | S6+S7+S9+S10 | T3 | P2 |
| J3.42 | CO2 electroreduction MEA with carbonate crossover | Weng et al., *Energy & Environmental Science* 12 (2019) | CO2 utilisation and carbonate crossover | S7+S10+S9 | T3 | P2 |
| J3.43 | Bipolar membrane electrodialysis process model | Culcasi et al., *Chemical Engineering Journal* 437 (2022) | Acid and base production versus current | S2+S1+S10 | T3 | P2 |
| J3.44 | Thin-gap flow cell for organic electrosynthesis | Rode et al., *Journal of The Electrochemical Society* 155 (2008) | Conversion and selectivity versus flow and current | S2+S10 | T3 | P2 |
| J3.45 | CO2 GDE flow cell at high single-pass conversion | Kas et al., *ACS Sustainable Chemistry & Engineering* 9 (2021) | Local current and conversion along the channel | S2+S8+S10 | T3 | P2 |
| J3.46 | Bipolar membrane water dissociation | Bui et al., *ACS Applied Materials & Interfaces* 12 (2020) | Current-voltage curve with field-enhanced dissociation | S3+S10 | T3 | P2 |
| J3.47 | Pulsed CO2 electrolysis on copper | Bui et al., *ACS Energy Letters* 6 (2021) | Local pH and product currents under pulses | S4+S10 | T3 | P2 |
| J3.48 | MSMR open-circuit potential model | Verbrugge et al., *Journal of The Electrochemical Society* 164 (2017) | Fick diffusivity from the OCV curve, and what a potential step averages | S4 | T3 | P2 |
| J3.49 | Silicon/graphite composite negative electrode DFN | Ai et al., *Journal of Power Sources* 527 (2022) | Voltage and per-material lithiation | S8+S10 | T3 | P2 |
| J3.50 | Coupled degradation mechanisms in one cell model | O'Kane et al., *Physical Chemistry Chemical Physics* 24 (2022) | Capacity and resistance versus cycles | S8+S10+S1 | T2 | P3 |
| J3.51 | 2-D flow-between capacitive deionization cell | Hemmatifar et al., *The Journal of Physical Chemistry C* 119 (2015) | Effluent concentration versus time | S6+S10+S4 | T2 | P3 |
| J3.52 | Na-ion intercalation desalination cell | Smith & Dmello, *Journal of The Electrochemical Society* 163 (2016) | Desalination energy and utilisation of Tables II and III | S4+S6+S7+S10 | T1 | P3 |
| J3.53 | Double layer in CO2 electroreduction (GMPNP) | Bohra et al., *Energy & Environmental Science* 12 (2019) | Potential, cation and CO2 profiles near the cathode | S3+S10 | T3 | P3 |
| J3.54 | Electrochemical pH-swing CO2 capture with quinones | Jin et al., *Energy & Environmental Science* 13 (2020) | Minimum work and capture per cycle | S1+S10 | T3 | P3 |

**Gallery angle for J3.** J3.4 is one of the most-cited models in the whole
catalog and is *structurally* a reactor–particle coupling (`S8`) — the same Schur
machinery as D1.4. Demonstrating that pymrm solves DFN with the identical code
pattern as a packed-bed–pellet model is a strong statement about the library's
generality, and it reaches a large audience outside classical reaction engineering.

## J4 — Biochemical reactors

| ID | Model | Canonical reference | Predicts | S | T | P |
|---|---|---|---|---|---|---|
| J4.1 | Monod | Monod (1949) | μ(S) | S1 | T0 | P1 |
| J4.2 | Haldane / Andrews substrate inhibition | Andrews (1968) | Inhibition at high S | S1 | T0 | P1 |
| J4.3 | Contois / Moser / Tessier | — | Alternative growth laws | S1 | T1 | P2 |
| J4.4 | Luedeking–Piret | *J. Biochem. Microbiol.* 1 (1959) | Growth/non-growth product formation | S1 | T0 | P1 |
| J4.5 | Herbert–Pirt maintenance | — | Substrate partition to maintenance | S1 | T0 | P1 |
| J4.6 | Michaelis–Menten / Briggs–Haldane | (1913); (1925) | Enzyme kinetics | S1 | T0 | P1 |
| J4.7 | Immobilised enzyme/biofilm pellet | Atkinson; Characklis | Diffusion-limited biocatalysis (= B1.1 with MM kinetics) | S3 | T0 | **P1** |
| J4.8 | **ASM1 activated sludge** | Henze et al., IWA (1987) | Wastewater plant dynamics | S1 | T1 | P1 |
| J4.9 | **ADM1 anaerobic digestion** | Batstone et al., IWA (2002) | Digester dynamics, biogas | S1+S10 | T1 | P1 |
| J4.10 | Biofilm reactor model | Wanner & Gujer (1986) | Multispecies biofilm gradients | S12+S4+S5 | T1 | P2 |
| J4.11 | Fed-batch fermentation optimisation | — | Feeding policy | S1 | T1 | P2 |
| J4.12 | Flux balance analysis | Palsson | Metabolic yields (constraint-based, not PDE) | — | T1 | P3 |
| J4.13 | One-stage partial nitritation-anammox biofilm | Hao et al., *Biotechnology and Bioengineering* 77 (2002) | Nitrogen removal versus bulk O2 | S4+S5+S7 | T1 | P1 |
| J4.14 | Light-limited microalgae growth in photobioreactors | Huesemann et al., *Biotechnology and Bioengineering* 110 (2013) | Biomass productivity versus depth and irradiance | S1+S3 | T1 | P1 |
| J4.15 | Enzymatic cellulose saccharification (NREL) | Kadam et al., *Biotechnology Progress* 20 (2004) | Glucose and cellobiose versus time | S1+S10 | T1 | P1 |
| J4.16 | Aerobic granular sludge SBR | de Kreuk et al., *Biotechnology and Bioengineering* 97 (2007) | N and P removal versus O2 and granule size | S3+S4+S7 | T2 | P2 |
| J4.17 | Compartment model of a large aerated fermenter | Vrábel et al., *Chemical Engineering Science* 55 (2000) | Substrate gradients and their effect on yield | S1+S7+S4 | T2 | P2 |
| J4.18 | Syngas and CO2 gas fermentation in a bubble column | Benalcázar et al., *Biotechnology for Biofuels* 13 (2020) | Gas conversion and product titre | S4+S7+S10 | T3 | P2 |
| J4.19 | What the half-saturation constant of a PET hydrolase counts | Arnling Bååth et al., *JACS Au* 2 (2022) | Half-saturation constant against binding sites, enzyme on the solid subtracted | S10 | T3 | P2 |

**Note.** J4.7 is literally the Thiele problem (B1.1) with Michaelis–Menten
kinetics. Cross-linking it makes the gallery's structure-code axis pay off
visibly: a bioengineer arriving at J4.7 discovers B1.1 and the whole `S3` family.

## J5 — Polymerisation reactors

| ID | Model | Canonical reference | Predicts | S | T | P |
|---|---|---|---|---|---|---|
| J5.1 | Method of moments (free radical) | Ray, *Rev. Macromol. Chem.* 8 (1972) | Mn, Mw, PDI | S1 | T0 | **P1** |
| J5.2 | Flory–Schulz / most probable distribution | — | MWD baseline | S1 | T0 | P1 |
| J5.3 | Gel (Trommsdorff–Norrish) effect | Chiu, Carratt & Soong (1983) | Autoacceleration, runaway | S1 | T0 | P1 |
| J5.4 | Multigrain model | Floyd, Choi, Taylor & Ray (1986) | Ziegler–Natta particle growth | S8 | T1 | P2 |
| J5.5 | Polymer particle growth / broken-grain | — | Fragmentation and diffusion limitation | S8+S12 | T2 | P3 |
| J5.6 | Smith–Ewart emulsion polymerisation | (1948) | Particle number, rate | S1+S11 | T0 | P2 |
| J5.7 | Full MWD via PBE / Galerkin | Wulkow | Weight average hardly depends on the moment closure | S1+S11 | T2 | P3 |
| J5.8 | Multi-site Ziegler–Natta deconvolution | Soares & Hamielec | MWD from site heterogeneity | none | T1 | P2 |

## J6 — Emerging / cross-cutting

| ID | Model | Canonical reference | Predicts | S | T | P |
|---|---|---|---|---|---|---|
| J6.1 | Photoreactor LVRPA / six-flux | Cassano & Alfano, *Catal. Today* 58 (2000); Brucato & Rizzuti | Local photon absorption rate | S6 | T1 | P2 |
| J6.2 | Photocatalytic degradation kinetics | Langmuir–Hinshelwood + LVRPA | Rate vs irradiance | S3 | T2 | P2 |
| J6.3 | Non-thermal plasma reactor (DBD) | Bogaerts et al.; Aerts et al., *ChemSusChem* 8 (2015) | Conversion, energy efficiency | S1 | T3 | P3 |
| J6.4 | Microwave / induction-heated reactor | Ayappa et al., *Chemical Engineering Science* 46 (1991) | Non-uniform volumetric heating | S6 | T3 | P3 |
| J6.5 | Sonochemical reactor | Storey & Szeri, *Proceedings of the Royal Society A* 456 (2000) | Cavitation-driven rates | S1 | T3 | P3 |
| J6.6 | Digital-twin / data-driven hybrid | Physics-informed NN literature | Hybrid closure fitting | — | T3 | P3 |
| J6.7 | Microphotoreactor with light absorption and diffusion | Aillet et al., *AIChE Journal* 61 (2015) | Conversion lost by the light gradient, the velocity profile and both together | S6+S5 | T2 | P1 |
| J6.8 | Photocatalytic film on a channel wall: light, diffusion and flow | Visan et al., *Industrial & Engineering Chemistry Research* 58 (2019) | Apparent order of the rate in light intensity | S3+S6+S7 | T2 | P1 |
| J6.9 | Photon flux in flow photomicroreactors by actinometry | Roibu et al., *Scientific Reports* 8 (2018) | Photon flux and optical path length | S2+S6 | T2 | P1 |
| J6.10 | Plasma CO2 conversion benchmark | Snoeckx & Bogaerts, *Chemical Society Reviews* 46 (2017) | Conversion versus specific energy input | S6+S10 | T2 | P2 |
| J6.11 | Thermal CO2 splitting in microwave plasma with quenching | Vermeiren & Bogaerts, *The Journal of Physical Chemistry C* 124 (2020) | CO yield versus quench rate | S2+S1 | T3 | P2 |
| J6.12 | Plasma nitrogen fixation to NOx in a gliding arc | Vervloessem et al., *ACS Sustainable Chemistry & Engineering* 8 (2020) | NOx yield and energy cost | S2+S1 | T3 | P2 |
| J6.13 | CO2 vibrational kinetics in microwave plasma | Kozak & Bogaerts, *Plasma Sources Science and Technology* 23 (2014) | Vibrational distribution and dissociation rate | S1 | T2 | P3 |
| J6.14 | Plasma dry reforming of methane in a DBD | Snoeckx et al., *The Journal of Physical Chemistry C* 117 (2013) | Conversions and selectivities versus SEI | S1 | T2 | P3 |
| J6.15 | Plasma-catalytic NH3 synthesis in a DBD | van 't Veer et al., *The Journal of Physical Chemistry C* 124 (2020) | NH3 yield from micro-discharges and afterglows | S1+S10 | T3 | P3 |


## J7: Solar thermochemical reactors

Added 2026-12-13 from a literature survey of 2000 to 2026 (plus missed earlier classics); full references with DOIs, what a page would reproduce and why each case was chosen are in [`catalog-extension-2026-12.yaml`](catalog-extension-2026-12.yaml).

| ID | Model | Canonical reference | Predicts | S | T | P |
|---|---|---|---|---|---|---|
| J7.1 | Ceria nonstoichiometry and two-step splitting cycle | Bulfin et al., *Energy & Fuels* 29 (2015) | Fuel yield and efficiency versus reduction T and pO2 | S1+S2+S10 | T1 | P1 |
| J7.2 | Ceria redox kinetics and oxygen diffusion | Bulfin et al., *The Journal of Physical Chemistry C* 117 (2013) | Reduction and re-oxidation rates | S1+S3+S4 | T2 | P1 |
| J7.3 | Solar ceria reticulated-porous-ceramic reactor | Marxer et al., *Energy & Environmental Science* 10 (2017) | Fuel production per cycle | S1+S4 | T2 | P2 |
| J7.4 | Solar ZnO dissociation with an ablative bed | Schunk et al., *Chemical Engineering Journal* 150 (2009) | Ablation rate and receiver temperature | S4+S12 | T2 | P2 |
| J7.5 | Solar packed-bed gasification | Piatkowski & Steinfeld, *AIChE Journal* 57 (2011) | Bed temperature and syngas production | S4+S12+S7 | T2 | P2 |
| J7.6 | Moving particle bed with solid heat recuperation | Ermanoski et al., *Journal of Solar Energy Engineering* 135 (2013) | Recuperation effectiveness and cycle efficiency | S4+S7 | T3 | P3 |



## J8: Pharmaceutical processing and freeze-drying

Added 2026-12-13 from a literature survey of 2000 to 2026 (plus missed earlier classics); full references with DOIs, what a page would reproduce and why each case was chosen are in [`catalog-extension-2026-12.yaml`](catalog-extension-2026-12.yaml).

| ID | Model | Canonical reference | Predicts | S | T | P |
|---|---|---|---|---|---|---|
| J8.1 | Vial freeze-drying, primary drying (Velardi-Barresi) | Velardi & Barresi, *Chemical Engineering Research and Design* 86 (2008) | Sublimation front and product temperature | S12+S4+S7 | T1 | P1 |
| J8.2 | Continuous spin freeze-drying with infrared heating | Van Bockstal et al., *European Journal of Pharmaceutics and Biopharmaceutics* 114 (2017) | Drying time and front position | S12+S3+S13 | T3 | P2 |


---

## Coverage summary

Counts below are generated from the tables in these three files, not estimated.

| Section | Entries | P1 |
|---|---|---|
| A — transport closures | 46 | 32 |
| B — particle & non-catalytic | 40 | 22 |
| C — kinetics | 49 | 29 |
| D — fixed bed | 34 | 16 |
| E — fluidised bed | 21 | 8 |
| F — gas–liquid & slurry | 29 | 19 |
| G — trickle bed | 13 | 7 |
| H — membrane | 19 | 11 |
| I — structured/intensified | 40 | 13 |
| J — adjacent operations | 151 | 63 |
| **Total** | **442** | **220** |

442 catalogued models, of which 220 are marked P1 — but P1 means "good candidate
for an early page", not "must build 154 pages". A sustainable pace of one page
per week reaches a credible gallery (~50 pages spanning every section) in a year;
the full catalog is a multi-year community effort, which is the argument for
making outside contribution easy from day one.

Note that P1 density is highest in A (transport closures) because correlation
pages are cheap — load data, plot correlation, show deviation. Those pages are
individually less impressive than a coupled reactor model but they are what
makes the gallery *useful*, since a modeller picking closures needs exactly that
comparison and rarely finds it in one place.
