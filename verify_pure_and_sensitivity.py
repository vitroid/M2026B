#!/usr/bin/env python3
"""Pure-component benchmark and parameter sensitivity analysis for M2026B Appendix.

Computes:
  1. Pure-component dissociation pressures P_diss(273.15 K) and isobaric T_diss(50 atm)
     for our 3-shell Kihara + PR-EOS model vs. standard literature experimental values.
  2. Sensitivity of Maekawa's Kr + C2H6 (E2) topology and twin-floating-island window
     to the empty-hydrate free-energy gap dmu_gap = mu_beta(sI) - mu_beta(sII) and
     to guest well depths eps_k(Kr), eps_k(C2H6).
  3. Sensitivity of CH4 + CF4 (EP) eutectic valley depth to dmu_gap.
  4. Quantitative effect of dissolved CO2 water activity (a_w < 1) on the CO2 + C3H8 (E1)
     floating-island dome at 50 atm.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from vdwp.eos import pr_eos_mixture
from vdwp.equilibrium import (
    HydrateSystem,
    compute_binary_three_phase_ridge,
    solve_dissociation_pressure,
    solve_dissociation_temperature,
)
from vdwp.physconst import ATM_TO_PA, R_KJ
from vdwp.reference import delta_mu_beta_water

from guests import DEFAULT_STRUCTURES, GUEST_BY_NAME

# Standard experimental pure-hydrate dissociation pressures at 273.15 K [MPa]
# (Sloan & Koh 2008 Table 4.x / Maekawa 2006 / Marshall 1964 / Barrer & Edge 1967)
PURE_EXP_273_15K = {
    "Ar": (9.1, "sII", "Marshall et al. (1964)"),
    "O2": (12.0, "sII", "van Cleeff & Diepen (1960)"),
    "N2": (16.2, "sII", "Marshall et al. (1964)"),
    "Kr": (1.45, "sII", "Barrer & Edge (1967)"),
    "CH4": (2.56, "sI", "Sloan & Koh (2008)"),
    "Xe": (0.15, "sI", "Ohgaki et al. / Sloan & Koh (2008)"),
    "C2H4": (0.55, "sI", "Diepen & Scheffer (1950)"),
    "CO2": (1.26, "sI", "Sloan & Koh (2008)"),
    "CF4": (4.15, "sI", "Sugahara et al. (2004)"),
    "C2H6": (0.488, "sI", "Deaton & Frost / Maekawa (2006)"),
    "C3H8": (0.176, "sII", "Deaton & Frost / Sloan & Koh (2008)"),
    "iC4H10": (0.113, "sII", "Sloan & Koh (2008)"),
}


def safe_p_diss(T: float, guest, st) -> float:
    for p_lo, p_hi in [(1e3, 3e6), (1e3, 3e7), (1e3, 2e8)]:
        try:
            return solve_dissociation_pressure(
                T, guest, st, use_eos=True, P_min=p_lo, P_max=p_hi, n_grid=200
            ) / 1e6
        except ValueError:
            pass
    return np.nan


def safe_t_diss(P_Pa: float, guest, st, water_activity: float = 1.0) -> float:
    try:
        return solve_dissociation_temperature(
            P_Pa, guest, st, use_eos=True, T_min=160.0, T_max=320.0,
            n_grid=200, water_activity=water_activity
        )
    except ValueError:
        return np.nan


def benchmark_pure_components() -> None:
    print("=== 1. Pure-component benchmark (3-shell Kihara + PR-EOS) ===")
    print(f"{'Guest':7s} {'Exp St':6s} {'Mod St':6s} {'P_exp(273.15)':>13s} {'P_mod(273.15)':>13s} {'Err%':>7s} {'T_mod(50atm)':>13s}")
    sI, sII = DEFAULT_STRUCTURES
    for name, (p_exp, st_exp, _ref) in PURE_EXP_273_15K.items():
        g = GUEST_BY_NAME[name]
        p1 = safe_p_diss(273.15, g, sI)
        p2 = safe_p_diss(273.15, g, sII)
        if np.isfinite(p1) and (not np.isfinite(p2) or p1 <= p2):
            p_mod, st_mod = p1, "sI"
        else:
            p_mod, st_mod = p2, "sII"
        err = 100.0 * (p_mod - p_exp) / p_exp
        t1 = safe_t_diss(50.0 * ATM_TO_PA, g, sI)
        t2 = safe_t_diss(50.0 * ATM_TO_PA, g, sII)
        t_mod = np.nanmax([t1, t2])
        print(f"{name:7s} {st_exp:6s} {st_mod:6s} {p_exp:13.3f} {p_mod:13.3f} {err:+7.1f}% {t_mod:13.2f}")


def analyze_kr_c2h6(gC2, gKr, sI, sII, P_atm: float = 7.0) -> dict:
    P_Pa = P_atm * ATM_TO_PA
    ridges, quads = compute_binary_three_phase_ridge(
        P_Pa, (gC2, gKr), (sI, sII), use_eos=True, n_y=45, T_min=230.0, T_max=295.0, n_grid=160
    )
    y = np.array([p.y2_gas for p in ridges[sI.name]])
    t1 = np.array([p.T_diss for p in ridges[sI.name]])
    t2 = np.array([p.T_diss for p in ridges[sII.name]])
    t1c = np.where(np.isfinite(t1), t1, -np.inf)
    t2c = np.where(np.isfinite(t2), t2, -np.inf)
    t_pure_c2 = float(max(t1c[0], t2c[0]))

    if not quads:
        return {"type": "Single", "T_pure": t_pure_c2}

    q = quads[0]
    t_eut = float(q.T)
    y_eut = float(q.y2_gas)
    # Check interior peaks on each side of q
    left_mask = (y > 1e-4) & (y < y_eut - 1e-4) & (t1c >= t2c)
    right_mask = (y > y_eut + 1e-4) & (y < 1.0 - 1e-4) & (t2c >= t1c)
    t_pk_sI = float(np.max(t1c[left_mask])) if np.any(left_mask) else t_eut
    t_pk_sII = float(np.max(t2c[right_mask])) if np.any(right_mask) else t_eut
    has_left_pk = (t_pk_sI > max(t_pure_c2, t_eut) + 1e-3)
    has_right_pk = (t_pk_sII > max(float(max(t1c[-1], t2c[-1])), t_eut) + 1e-3)

    if has_left_pk and has_right_pk:
        topo = "E2"
    elif has_left_pk or has_right_pk:
        topo = "E1"
    else:
        topo = "E0/P"

    # Twin detached island window requires T > max(T_pure_c2, T_eut) and T < min(t_pk_sI, t_pk_sII)
    t_lo_twin = max(t_pure_c2, t_eut)
    t_hi_twin = min(t_pk_sI, t_pk_sII)
    dt_twin = max(0.0, t_hi_twin - t_lo_twin)
    return {
        "type": topo,
        "y_eut": y_eut,
        "T_pure": t_pure_c2,
        "T_eut": t_eut,
        "T_pk_sI": t_pk_sI,
        "T_pk_sII": t_pk_sII,
        "dT_twin": dt_twin,
        "dT_sI_above_eut": t_pk_sI - t_eut,
    }


def sensitivity_kr_c2h6() -> None:
    print("\n=== 2. Sensitivity of Kr + C2H6 (7 atm) to dmu_gap and eps_k ===")
    sI0, sII0 = DEFAULT_STRUCTURES
    gC2_0, gKr_0 = GUEST_BY_NAME["C2H6"], GUEST_BY_NAME["Kr"]
    # Baseline gap: sI.dmu0 - sII.dmu0 = 0.0811 kJ/mol
    base_gap = sI0.dmu0 - sII0.dmu0
    print(f"Baseline dmu0(sI)-dmu0(sII) = {base_gap:.4f} kJ/mol (sI={sI0.dmu0:.4f}, sII={sII0.dmu0:.4f})")

    print("\n  (a) Varying empty-hydrate gap dmu(sI) - dmu(sII) [kJ/mol] (keeping sI fixed):")
    for gap in [0.00, 0.04, 0.0811, 0.12, 0.16, 0.20, 0.25]:
        sII = replace(sII0, dmu0=sI0.dmu0 - gap)
        r = analyze_kr_c2h6(gC2_0, gKr_0, sI0, sII, P_atm=7.0)
        if r["type"] == "Single":
            print(f"    gap={gap:6.4f}: Single (no crossing)")
        else:
            print(
                f"    gap={gap:6.4f}: {r['type']:4s} | y_eut={r['y_eut']:.3f}, "
                f"T_pure={r['T_pure']:.2f}, T_eut={r['T_eut']:.2f}, "
                f"T_pk(sI)={r['T_pk_sI']:.2f}, T_pk(sII)={r['T_pk_sII']:.2f}, "
                f"dT_twin={r['dT_twin']:.2f} K"
            )

    print("\n  (b) Varying eps_k(Kr) around 181.480 K:")
    for scale in [0.95, 0.98, 1.00, 1.02, 1.05]:
        gKr = replace(gKr_0, eps_k=gKr_0.eps_k * scale)
        r = analyze_kr_c2h6(gC2_0, gKr, sI0, sII0, P_atm=7.0)
        print(
            f"    eps(Kr)*{scale:.2f} ({gKr.eps_k:.2f} K): {r['type']:4s} | y_eut={r.get('y_eut', np.nan):.3f}, "
            f"T_pure={r['T_pure']:.2f}, T_eut={r.get('T_eut', np.nan):.2f}, "
            f"T_pk(sI)={r.get('T_pk_sI', np.nan):.2f}, T_pk(sII)={r.get('T_pk_sII', np.nan):.2f}, "
            f"dT_twin={r.get('dT_twin', 0.0):.2f} K"
        )

    print("\n  (c) Varying eps_k(C2H6) around baseline:")
    for scale in [0.97, 0.985, 1.00, 1.015, 1.03]:
        gC2 = replace(gC2_0, eps_k=gC2_0.eps_k * scale)
        r = analyze_kr_c2h6(gC2, gKr_0, sI0, sII0, P_atm=7.0)
        print(
            f"    eps(C2H6)*{scale:.3f} ({gC2.eps_k:.2f} K): {r['type']:4s} | y_eut={r.get('y_eut', np.nan):.3f}, "
            f"T_pure={r['T_pure']:.2f}, T_eut={r.get('T_eut', np.nan):.2f}, "
            f"T_pk(sI)={r.get('T_pk_sI', np.nan):.2f}, T_pk(sII)={r.get('T_pk_sII', np.nan):.2f}, "
            f"dT_twin={r.get('dT_twin', 0.0):.2f} K"
        )


def sensitivity_ch4_cf4() -> None:
    print("\n=== 3. Sensitivity of CH4 + CF4 (50 atm, EP) to dmu_gap ===")
    sI0, sII0 = DEFAULT_STRUCTURES
    gCH4, gCF4 = GUEST_BY_NAME["CH4"], GUEST_BY_NAME["CF4"]
    for gap in [0.04, 0.06, 0.0811, 0.10, 0.12]:
        sII = replace(sII0, dmu0=sI0.dmu0 - gap)
        ridges, quads = compute_binary_three_phase_ridge(
            50.0 * ATM_TO_PA, (gCH4, gCF4), (sI0, sII), use_eos=True, n_y=40, T_min=200.0, T_max=295.0, n_grid=160
        )
        t_pure = ridges[sI0.name][0].T_diss
        t2 = np.array([p.T_diss for p in ridges[sII.name]])
        t2_max = float(np.nanmax(t2))
        q_str = ", ".join(f"({q.y2_gas:.4f}, {q.T:.2f} K)" for q in quads)
        valley = (t_pure - quads[0].T) if quads else np.nan
        print(
            f"  gap={gap:6.4f}: n_quad={len(quads)}, T_pure(CH4)={t_pure:.2f} K, "
            f"T_pk(sII)={t2_max:.2f} K, valley={valley:+.3f} K, quads=[{q_str}]"
        )


def sensitivity_co2_water_activity() -> None:
    print("\n=== 4. Effect of CO2 aqueous solubility (a_w < 1) on CO2 + C3H8 (E1, 50 atm) ===")
    sI0, sII0 = DEFAULT_STRUCTURES
    gCO2, gC3 = GUEST_BY_NAME["CO2"], GUEST_BY_NAME["C3H8"]
    # At 50 atm and 285 K, CO2 solubility in liquid water is x_CO2 ~ 0.015-0.020 -> a_w ~ 0.980-0.985
    for aw in [1.000, 0.990, 0.980]:
        ridges, quads = compute_binary_three_phase_ridge(
            50.0 * ATM_TO_PA, (gCO2, gC3), (sI0, sII0), use_eos=True, n_y=40,
            T_min=260.0, T_max=295.0, n_grid=160, water_activity=aw
        )
        t_pure_co2 = ridges[sI0.name][0].T_diss
        t_pure_c3 = ridges[sII0.name][-1].T_diss
        t_pk_sII = float(np.nanmax([p.T_diss for p in ridges[sII0.name]]))
        q = quads[0]
        print(
            f"  a_w={aw:.3f}: T_pure(CO2)={t_pure_co2:.2f} K, Q1=({q.y2_gas:.4f}, {q.T:.2f} K), "
            f"T_pk(sII)={t_pk_sII:.2f} K (dT above CO2 = +{t_pk_sII - t_pure_co2:.2f} K), "
            f"T_pure(C3H8)={t_pure_c3:.2f} K"
        )


def main() -> None:
    benchmark_pure_components()
    sensitivity_kr_c2h6()
    sensitivity_ch4_cf4()
    sensitivity_co2_water_activity()


if __name__ == "__main__":
    main()
