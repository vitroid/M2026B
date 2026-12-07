#!/usr/bin/env python3
"""Generate Figure 7: Pressure-driven topological transitions of binary sI/sII
dissociation curves within single non-polar guest pairs (3-shell Kihara).

Shows how sweeping pressure P drives a single pair across the 6-family taxonomy
as small-cage stabilization overtakes dilution loss:
  (a) CO2 + C3H8 (ideal gas, 273.15 K): P -> E0 -> E1
  (b) C3H8 + C2H4 (ideal gas, 273.15 K): E0 -> E1 -> P
  (c) C2H6 + Kr (PR-EOS+VLE, isobaric T_diss at 5, 7, 15 atm): birth & evolution
      of the E2 twin-floating-island window (Maekawa 2006 system)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scipy.optimize import brentq

from vdwp.eos import pr_eos_mixture
from vdwp.equilibrium import HydrateSystem
from vdwp.physconst import ATM_TO_PA, R_KJ
from vdwp.reference import delta_mu_beta_water

from guests import DEFAULT_STRUCTURES, GUEST_BY_NAME


def eval_ideal_D(T: float, P_atm: float, gA, gB, al: np.ndarray):
    Pa = P_atm * ATM_TO_PA
    sysP = HydrateSystem(T, Pa, (gA, gB), DEFAULT_STRUCTURES, n_grid=200)
    fA = Pa * (1.0 - al)
    fB = Pa * al
    res = {}
    for st in DEFAULT_STRUCTURES:
        v = np.full_like(al, sysP.dmu_bW[st.name], dtype=float)
        for cage, cnt in st.cage_counts.items():
            cA, cB = sysP.langmuir[st.name][cage]
            v -= (cnt / st.nw) * R_KJ * T * np.log1p(cA * fA + cB * fB)
        res[st.name] = v
    return res["sI"], res["sII"]


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9.5})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    al = np.linspace(0.0, 1.0, 501)

    # -----------------------------------------------------------------------
    # (a) CO2 + C3H8 at 273.15 K (ideal gas): P (0.5 atm) -> E0 (1 atm) -> E1 (5, 20 atm)
    #     Plot -D(alpha) + shift (higher = MORE stable, matching T_diss orientation!)
    # -----------------------------------------------------------------------
    ax = axes[0]
    gA, gB = GUEST_BY_NAME["CO2"], GUEST_BY_NAME["C3H8"]
    specs_a = [
        (0.5, "0.5 atm (P)", ":"),
        (1.0, "1.0 atm (E0)", "--"),
        (5.0, "5.0 atm (E1)", "-."),
        (20.0, "20 atm (E1)", "-"),
    ]
    for P_atm, lbl, ls in specs_a:
        d1, d2 = eval_ideal_D(273.15, P_atm, gA, gB, al)
        d = np.minimum(d1, d2)
        # Shift so left endpoint sits at 0 -> directly visualizes relative stability
        y_stab = -(d - d[0])
        w_sI = d1 <= d2
        ax.plot(np.where(w_sI, al, np.nan), np.where(w_sI, y_stab, np.nan), color="tab:blue", ls=ls, lw=2.1)
        ax.plot(np.where(~w_sI, al, np.nan), np.where(~w_sI, y_stab, np.nan), color="tab:orange", ls=ls, lw=2.1, label=lbl)
        # Mark crossing
        ic = np.where((d1[:-1] - d2[:-1]) * (d1[1:] - d2[1:]) < 0)[0]
        for k in ic:
            ax.plot(al[k], y_stab[k], "ko", ms=4.5, zorder=6)
    ax.axhline(0.0, color="#888888", lw=0.7, alpha=0.5)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel(r"Guest mole fraction $y_{\mathrm{C_3H_8}}$")
    ax.set_ylabel(r"Relative stability $-[D(\alpha) - D(0)]$ [kJ/mol]")
    ax.set_title(r"(a) $\mathrm{CO_2 + C_3H_8}$ (273.15 K): P $\to$ E0 $\to$ E1", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # -----------------------------------------------------------------------
    # (b) C3H8 + C2H4 at 273.15 K (ideal gas): E0 (10, 50 atm) -> E1 (100 atm) -> P (250 atm)
    # -----------------------------------------------------------------------
    ax = axes[1]
    gA, gB = GUEST_BY_NAME["C3H8"], GUEST_BY_NAME["C2H4"]
    specs_b = [
        (10.0, "10 atm (E0)", ":"),
        (50.0, "50 atm (E0)", "--"),
        (100.0, "100 atm (E1)", "-."),
        (250.0, "250 atm (P)", "-"),
    ]
    for P_atm, lbl, ls in specs_b:
        d1, d2 = eval_ideal_D(273.15, P_atm, gA, gB, al)
        d = np.minimum(d1, d2)
        y_stab = -(d - d[0])
        w_sI = d1 <= d2
        ax.plot(np.where(w_sI, al, np.nan), np.where(w_sI, y_stab, np.nan), color="tab:blue", ls=ls, lw=2.1)
        ax.plot(np.where(~w_sI, al, np.nan), np.where(~w_sI, y_stab, np.nan), color="tab:orange", ls=ls, lw=2.1, label=lbl)
        ic = np.where((d1[:-1] - d2[:-1]) * (d1[1:] - d2[1:]) < 0)[0]
        for k in ic:
            ax.plot(al[k], y_stab[k], "ko", ms=4.5, zorder=6)
    ax.axhline(0.0, color="#888888", lw=0.7, alpha=0.5)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel(r"Guest mole fraction $y_{\mathrm{C_2H_4}}$")
    ax.set_ylabel(r"Relative stability $-[D(\alpha) - D(0)]$ [kJ/mol]")
    ax.set_title(r"(b) $\mathrm{C_3H_8 + C_2H_4}$ (273.15 K): E0 $\to$ E1 $\to$ P", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # -----------------------------------------------------------------------
    # (c) C2H6 + Kr (PR-EOS): Isobaric T_diss - T_diss(C2H6) at 5, 7, 15 atm
    # -----------------------------------------------------------------------
    ax = axes[2]
    gC2, gKr = GUEST_BY_NAME["C2H6"], GUEST_BY_NAME["Kr"]
    ys_c = np.linspace(0.0, 0.92, 47)

    # Precompute Langmuir constants on a temperature grid for fast interpolation
    T_tab = np.linspace(265.0, 295.0, 31)
    L_tab = {st.name: {c: np.zeros((len(T_tab), 2)) for c in st.cage_counts} for st in DEFAULT_STRUCTURES}
    for it, Tv in enumerate(T_tab):
        sysT = HydrateSystem(float(Tv), 7.0 * ATM_TO_PA, (gC2, gKr), DEFAULT_STRUCTURES, n_grid=160)
        for st in DEFAULT_STRUCTURES:
            for c in st.cage_counts:
                L_tab[st.name][c][it, :] = sysT.langmuir[st.name][c]

    def solve_T_fast(P_Pa: float, y2: float, st) -> float:
        def res(T: float) -> float:
            f_arr, _, _ = pr_eos_mixture(T, P_Pa, [1.0 - y2, y2], [gC2, gKr])
            f1, f2 = float(f_arr[0]), float(f_arr[1])
            val = delta_mu_beta_water(T, P_Pa, st)
            for c, cnt in st.cage_counts.items():
                c1 = float(np.interp(T, T_tab, L_tab[st.name][c][:, 0]))
                c2 = float(np.interp(T, T_tab, L_tab[st.name][c][:, 1]))
                val -= (cnt / st.nw) * R_KJ * T * np.log1p(c1 * f1 + c2 * f2)
            return val
        try:
            return float(brentq(res, 266.0, 294.0))
        except ValueError:
            return np.nan

    for P_atm, ls, lbl in [
        (5.0, "--", r"5 atm ($\Delta T_{\mathrm{2\text{-}isl}} = 0.30$ K)"),
        (7.0, "-", r"7 atm ($\Delta T_{\mathrm{2\text{-}isl}} = 0.29$ K)"),
        (15.0, ":", r"15 atm ($\Delta T_{\mathrm{2\text{-}isl}} = 0.07$ K)"),
    ]:
        P_Pa = P_atm * ATM_TO_PA
        t1 = np.array([solve_T_fast(P_Pa, float(y), DEFAULT_STRUCTURES[0]) for y in ys_c])
        t2 = np.array([solve_T_fast(P_Pa, float(y), DEFAULT_STRUCTURES[1]) for y in ys_c])
        t1c = np.where(np.isfinite(t1), t1, -np.inf)
        t2c = np.where(np.isfinite(t2), t2, -np.inf)
        tb = np.fmax(t1, t2)
        t0 = float(tb[0])
        ax.plot(np.where(t1c >= t2c, ys_c, np.nan), np.where(t1c >= t2c, t1 - t0, np.nan), color="tab:blue", ls=ls, lw=2.1)
        ax.plot(np.where(t2c >= t1c, ys_c, np.nan), np.where(t2c >= t1c, t2 - t0, np.nan), color="tab:orange", ls=ls, lw=2.1, label=lbl)
        # Mark eutectic crossing
        diff = t1 - t2
        for k in range(len(ys_c) - 1):
            if np.isfinite(diff[k]) and np.isfinite(diff[k + 1]) and diff[k] * diff[k + 1] < 0:
                frac = -diff[k] / (diff[k + 1] - diff[k])
                yq = ys_c[k] + frac * (ys_c[k + 1] - ys_c[k])
                tq = t1[k] + frac * (t1[k + 1] - t1[k])
                ax.plot(yq, tq - t0, "ko", ms=4.8, zorder=6)

    ax.axhline(0.0, color="#888888", lw=0.7, alpha=0.5)
    ax.axvline(0.25, color="tab:blue", ls=":", lw=0.8, alpha=0.5)
    ax.axvline(2.0 / 3.0, color="tab:orange", ls=":", lw=0.8, alpha=0.5)
    ax.text(0.25, -2.5, r"$1/4$", color="tab:blue", ha="center", fontsize=8.0)
    ax.text(2.0 / 3.0, -2.5, r"$2/3$", color="tab:orange", ha="center", fontsize=8.0)
    ax.set_xlim(-0.02, 0.96)
    ax.set_ylim(-2.8, 6.2)
    ax.set_xlabel(r"Gas mole fraction $y_{\mathrm{Kr}}$")
    ax.set_ylabel(r"$T_{\mathrm{diss}}(y_{\mathrm{Kr}}) - T_{\mathrm{diss}}(\text{pure }\mathrm{C_2H_6})$ [K]")
    ax.set_title(r"(c) $\mathrm{C_2H_6 + Kr}$ (PR-EOS): E2 window vs. $P$", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        "Pressure-Driven Topological Transitions Within Single Binary Hydrate Systems (Blue = sI, Orange = sII)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out = Path(__file__).resolve().parent / "paper" / "figures" / "fig7_pressure_transitions.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
