"""Curated non-polar / sparingly soluble guest parameter catalog for M2026B.

Uses the zero-fitting 3-shell crystallographic Kihara framework (M2026 Model B:
``SI_3SHELL_SK08`` / ``SII_3SHELL_SK08``, genice2 CS1/CS2 oxygen subshells +
TIP4P/Ice empty-hydrate gap 0.0811 kJ/mol) paired with literature Kihara parameters
(Sloan & Koh 2008 / Ballard & Sloan 2002 / Parrish & Prausnitz 1972) and NIST
critical properties for Peng--Robinson EOS + VLE condensation.

Water-miscible or strongly reactive polar guests (THF, isoxazole, H2S, Br2, etc.)
are intentionally excluded so that the pure-water / ice-Ih boundary (a_w = 1)
remains strictly consistent with M2026.

Designed so that alternative guest parameter tables can be plugged in
alongside ``SK08_NONPOLAR_GUESTS`` with zero changes to downstream scripts.
"""

from __future__ import annotations

from vdwp.models import (
    ETHANE_SK08,
    GuestParams,
    METHANE_SK08,
    SI_3SHELL_SK08,
    SII_3SHELL_SK08,
    StructureParams,
)

# ---------------------------------------------------------------------------
# Literature Kihara + NIST critical parameters (ordered roughly by size)
# ---------------------------------------------------------------------------

# 3-shell Kihara parameters for Ar and Kr: Parrish & Prausnitz (1972) hard-core
# radius (a) and diameter (sigma), with well depth (eps_k) calibrated ONLY to a
# single pure-component dissociation datum so the 3-shell potential reproduces
# pure-hydrate equilibria without any binary fitting:
#   - Ar: P_diss(273.5 K, sII) = 9.50 MPa (Marshall et al. 1964; Saito & Kobayashi 1965)
#   - Kr: P_diss(273.15 K, sII) = 1.45 MPa (Barrer & Edge 1967; Holder et al. 1980)
ARGON_3SHELL = GuestParams(
    name="Ar",
    a=0.1840,
    sigma=2.94340,
    eps_k=155.649,
    Tc=150.687,
    Pc=4.863e6,
    omega=-0.0022,
)

OXYGEN_PP72 = GuestParams(
    name="O2",
    a=0.3600,
    sigma=2.76730,
    eps_k=166.370,
    Tc=154.581,
    Pc=5.043e6,
    omega=0.0222,
)

NITROGEN_SK08 = GuestParams(
    name="N2",
    a=0.3526,
    sigma=3.13512,
    eps_k=127.426,
    Tc=126.192,
    Pc=3.3958e6,
    omega=0.0372,
)

KRYPTON_3SHELL = GuestParams(
    name="Kr",
    a=0.2300,
    sigma=2.97390,
    eps_k=181.480,
    Tc=209.480,
    Pc=5.525e6,
    omega=-0.0009,
)

# Legacy PP72 aliases retained for backward compatibility if needed
ARGON_PP72 = ARGON_3SHELL
KRYPTON_PP72 = KRYPTON_3SHELL

XENON_SK08 = GuestParams(
    name="Xe",
    a=0.2357,
    sigma=3.32968,
    eps_k=193.708,
    Tc=289.733,
    Pc=5.842e6,
    omega=0.0036,
)

ETHYLENE_PP72 = GuestParams(
    name="C2H4",
    a=0.4700,
    sigma=3.29100,
    eps_k=172.870,
    Tc=282.350,
    Pc=5.0418e6,
    omega=0.0866,
)

CO2_SK08 = GuestParams(
    name="CO2",
    a=0.6805,
    sigma=2.97638,
    eps_k=175.405,
    Tc=304.128,
    Pc=7.3773e6,
    omega=0.2239,
)

CF4_KIH = GuestParams(
    name="CF4",
    a=0.72783,
    sigma=3.13560,
    eps_k=153.890,
    Tc=227.510,
    Pc=3.750e6,
    omega=0.1785,
)

# Ballard & Sloan (2000) / Sloan & Koh (2008) Table 5.3 propane for 3-shell Kihara
PROPANE_BS00 = GuestParams(
    name="C3H8",
    a=0.6502,
    sigma=3.41670,
    eps_k=192.855,
    Tc=369.830,
    Pc=4.248e6,
    omega=0.1523,
)

ISOBUTANE_SK08 = GuestParams(
    name="iC4H10",
    a=0.8706,
    sigma=3.41691,
    eps_k=198.333,
    Tc=407.810,
    Pc=3.629e6,
    omega=0.1840,
)

NBUTANE_SK08 = GuestParams(
    name="nC4H10",
    a=0.9379,
    sigma=3.51726,
    eps_k=197.254,
    Tc=425.125,
    Pc=3.796e6,
    omega=0.2002,
)

#: Default 13-guest non-polar / sparingly soluble catalog ordered by size / structure class:
#:   small sII:   Ar, O2, N2, Kr
#:   medium sI:   CH4, Xe
#:   large sI:    C2H4, CO2, CF4, C2H6
#:   large sII:   C3H8, iC4H10, nC4H10 (help-gas only)
SK08_NONPOLAR_GUESTS: tuple[GuestParams, ...] = (
    ARGON_3SHELL,
    OXYGEN_PP72,
    NITROGEN_SK08,
    KRYPTON_3SHELL,
    METHANE_SK08,
    XENON_SK08,
    ETHYLENE_PP72,
    CO2_SK08,
    CF4_KIH,
    ETHANE_SK08,
    PROPANE_BS00,
    ISOBUTANE_SK08,
    NBUTANE_SK08,
)

GUEST_BY_NAME: dict[str, GuestParams] = {g.name: g for g in SK08_NONPOLAR_GUESTS}

DEFAULT_STRUCTURES: tuple[StructureParams, StructureParams] = (
    SI_3SHELL_SK08,
    SII_3SHELL_SK08,
)


# ---------------------------------------------------------------------------
# Loader for Naito's 36-guest pure-LJ parameter table (LJparam-naito.py / MT2022)
# ---------------------------------------------------------------------------

NAITO_CRITICAL_PROPS: dict[str, tuple[float, float, float]] = {
    "Methane": (190.564, 4.5992e6, 0.0115),
    "C2H2": (308.30, 6.138e6, 0.187),
    "Ethane": (305.32, 4.872e6, 0.0995),
    "C2H4": (282.35, 5.0418e6, 0.0866),
    "c-propane": (398.30, 5.5797e6, 0.130),
    "n-propane": (369.83, 4.248e6, 0.1523),
    "n-butane": (425.125, 3.796e6, 0.2002),
    "c-butane": (459.93, 4.985e6, 0.181),
    "i-butane": (407.81, 3.629e6, 0.1840),
    "c-pentane": (511.72, 4.515e6, 0.196),
    "Ar": (150.687, 4.863e6, -0.0022),
    "Kr": (209.48, 5.525e6, -0.0009),
    "Xe": (289.733, 5.842e6, 0.0036),
    "CO2": (304.128, 7.3773e6, 0.2239),
    "N2": (126.192, 3.3958e6, 0.0372),
    "O2": (154.581, 5.043e6, 0.0222),
    "CO": (132.86, 3.494e6, 0.045),
    "N2O": (309.52, 7.245e6, 0.141),
    "CF4": (227.51, 3.750e6, 0.1785),
}


def load_naito_lj_model(
    only_with_criticals: bool = False,
) -> tuple[tuple[GuestParams, ...], tuple[StructureParams, StructureParams]]:
    """Load Naito's 36-guest pure-LJ (a=0) catalog and MT2022 TIP4P/Ice 1-shell structures."""
    import importlib.util
    from dataclasses import replace
    from pathlib import Path

    from vdwp import crystals
    from vdwp.models import SI_PP72, SII_PP72

    path = Path(__file__).resolve().parent / "LJparam-naito.py"
    spec = importlib.util.spec_from_file_location("ljparam_naito", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    guests: list[GuestParams] = []
    for name, lj in mod.inter.items():
        if only_with_criticals and name not in NAITO_CRITICAL_PROPS:
            continue
        Tc, Pc, omega = NAITO_CRITICAL_PROPS.get(name, (200.0, 5.0e6, 0.0))
        guests.append(
            GuestParams(
                name=name,
                a=0.0,
                sigma=float(lj.sig),
                eps_k=float(lj.epsK),
                Tc=Tc,
                Pc=Pc,
                omega=omega,
            )
        )

    gap = crystals.mu_e["CS1"] - crystals.mu_e["CS2"]
    si_naito = replace(
        SI_PP72,
        radii={12: crystals.radii[12], 14: crystals.radii[14]},
        dmu0=1.264,
        dh0_ice=1.150,
    )
    sii_naito = replace(
        SII_PP72,
        radii={12: crystals.radii[12], 16: crystals.radii[16]},
        dmu0=1.264 - gap,
        dh0_ice=1.150 - gap,
    )
    return tuple(guests), (si_naito, sii_naito)

