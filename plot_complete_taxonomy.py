#!/usr/bin/env python3
"""Generate a complete 3x2 (6-class, 12-panel) master comparison figure of all 6 sI/sII transition topologies:

  Peritectic-like (M2026):
    1. P  (CH4 + C3H8, 50 atm)  -- 1 monotonic peritectic crossing + VLE plateau
    2. PP (CH4 + C2H6, 50 atm)  -- 2 peritectic crossings (re-entrant sI -> sII -> sI)

  Eutectic-like (M2026B, this work):
    3. E0 (C3H8 + C2H6, 50 atm) -- Simple V-eutectic (0 interior peaks)
    4. E1 (CO2 + C3H8, 50 atm)  -- Single-dome eutectic / 1 floating island
    5. E2 (C2H6 + Kr, 7 atm)    -- Double-dome M-eutectic / 2 floating islands (Maekawa 2006)
    6. EP (CH4 + CF4, 50 atm)   -- Hybrid re-entrant (eutectic Q1 + peritectic Q2, zero-VLE)

All 6 panels are computed in the exact same zero-fitting 3-shell Kihara model
(``SI_3SHELL_SK08`` / ``SII_3SHELL_SK08``, TIP4P/Ice empty-hydrate gap) with PR-EOS + VLE.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vdwp.equilibrium import compute_binary_three_phase_ridge, extract_binary_isothermal_domains
from vdwp.physconst import ATM_TO_PA

from guests import DEFAULT_STRUCTURES, GUEST_BY_NAME


CASES = [
    {
        "group": "peritectic",
        "code": "P: Monotonic Peritectic\n(Paper I)",
        "pair": ("CH4", "C3H8"),
        "P_atm": 50.0,
        "T_slice": 278.00,
        "ylim": (275.0, 301.5),
        "fingerprint": "No Lw+F gap at Q1\n(continuous sI/sII; VLE pinch)",
        "inset": "P",
    },
    {
        "group": "peritectic",
        "code": "PP: Re-entrant Peritectic\n(Paper I)",
        "pair": ("CH4", "C2H6"),
        "P_atm": 50.0,
        "T_slice": 282.00,
        "ylim": (277.5, 293.0),
        "fingerprint": "No Lw+F gap at Q1, Q2\n(continuous sII/sI across canyon)",
        "inset": "PP",
    },
    {
        "group": "eutectic",
        "code": "E0: Simple V-Eutectic\n(0 interior peaks)",
        "pair": ("C3H8", "C2H6"),
        "P_atm": 50.0,
        "T_slice": 276.50,
        "ylim": (273.5, 288.5),
        "fingerprint": "2 axis-anchored islands\n+ central Lw+F corridor",
        "inset": None,
    },
    {
        "group": "eutectic",
        "code": "E1: Single-Dome Eutectic\n(1 interior peak)",
        "pair": ("CO2", "C3H8"),
        "P_atm": 50.0,
        "T_slice": 286.20,
        "ylim": (276.5, 290.2),
        "fingerprint": "1 detached floating sII island\n(both pure hydrates unstable)",
        "inset": None,
    },
    {
        "group": "eutectic",
        "code": "E2: Double-Dome Eutectic\n(2 interior peaks; Maekawa 2006)",
        "pair": ("C2H6", "Kr"),
        "P_atm": 7.0,
        "T_slice": 277.38,
        "ylim": (272.5, 280.2),
        "fingerprint": "2 detached islands (sI & sII)\nsimultaneously suspended",
        "inset": "E2",
    },
    {
        "group": "eutectic",
        "code": "EP: Hybrid Re-entrant\n(Eutectic + Peritectic)",
        "pair": ("CH4", "CF4"),
        "P_atm": 50.0,
        "T_slice": 280.15,
        "ylim": (234.0, 283.0),
        "fingerprint": "Supercritical floating sII\n+ low-T sII->sI re-entrance",
        "inset": "EP",
    },
]


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 11.0})
    fig = plt.figure(figsize=(15.6, 14.4))
    gs = fig.add_gridspec(5, 3, height_ratios=[1.0, 0.92, 0.28, 1.0, 0.92], hspace=0.36, wspace=0.27)

    sA, sB = DEFAULT_STRUCTURES[0].name, DEFAULT_STRUCTURES[1].name
    axes_t = []
    axes_f = []

    for idx, spec in enumerate(CASES):
        block_row = idx // 3
        col = idx % 3
        gA = GUEST_BY_NAME[spec["pair"][0]]
        gB = GUEST_BY_NAME[spec["pair"][1]]
        P_Pa = spec["P_atm"] * ATM_TO_PA
        T_sl = spec["T_slice"]

        ridges, quads = compute_binary_three_phase_ridge(
            P_Pa, (gA, gB), DEFAULT_STRUCTURES, use_eos=True, n_y=45, T_min=160.0, T_max=320.0, n_grid=250
        )
        y = np.array([p.y2_gas for p in ridges[sA]], dtype=np.float64)
        t1 = np.array([p.T_diss for p in ridges[sA]], dtype=np.float64)
        t2 = np.array([p.T_diss for p in ridges[sB]], dtype=np.float64)
        t1c = np.where(np.isfinite(t1), t1, -np.inf)
        t2c = np.where(np.isfinite(t2), t2, -np.inf)

        # --- Top sub-row of block: T_diss(y2) ---
        ax1 = fig.add_subplot(gs[block_row * 3, col])
        axes_t.append(ax1)
        ax1.plot(y, t1, color="tab:blue", ls="--", lw=0.9, alpha=0.45)
        ax1.plot(y, t2, color="tab:orange", ls="--", lw=0.9, alpha=0.45)
        ax1.plot(np.where(t1c >= t2c, y, np.nan), np.where(t1c >= t2c, t1, np.nan), color="tab:blue", lw=2.4, label="sI")
        ax1.plot(np.where(t2c >= t1c, y, np.nan), np.where(t2c >= t1c, t2, np.nan), color="tab:orange", lw=2.4, label="sII")
        ax1.axhline(T_sl, color="crimson", ls="--", lw=1.3, label=f"$T={T_sl:.2f}$ K")
        for q in quads:
            ax1.plot(q.y2_gas, q.T, "ko", ms=5.2, zorder=5)

        ax1.set_xlim(-0.02, 1.02)
        ax1.set_ylim(*spec["ylim"])
        title_col = "#1b4f72" if spec["group"] == "peritectic" else "#7e2f00"
        ax1.set_title(
            f"{spec['code']}\n{gA.name} + {gB.name} ({spec['P_atm']:g} atm)",
            fontsize=11.0,
            fontweight="bold",
            color=title_col,
        )
        ax1.set_xlabel(f"Fluid {gB.name} fraction $y_2$")
        if col == 0:
            ax1.set_ylabel("Dissociation temp. $T_{\\mathrm{diss}}$ [K]")

        leg_loc = "upper left" if idx in (0, 1, 2) else ("lower center" if idx == 3 else "lower left")
        ax1.legend(loc=leg_loc, fontsize=8.8, framealpha=0.92)
        ax1.grid(True, alpha=0.28)

        # Clean zoomed insets (high zorder so main markers never bleed through)
        if spec["inset"] == "P":
            ax_in = ax1.inset_axes([0.36, 0.22, 0.58, 0.36])
            ax_in.set_zorder(10)
            ax_in.patch.set_facecolor("white")
            m = (y > 0) & (y <= 0.02)
            ax_in.semilogx(y[m], t1[m], color="tab:blue", lw=1.8)
            ax_in.semilogx(y[m], t2[m], color="tab:orange", lw=1.8)
            for q in quads:
                ax_in.plot(q.y2_gas, q.T, "ko", ms=4.2, zorder=6)
            ax_in.set_ylim(279.0, 286.0)
            ax_in.tick_params(labelsize=7.5)
            ax_in.set_title("Trace $Q_1$ (monotonic)", fontsize=8.0)
            ax_in.grid(True, alpha=0.25)
        elif spec["inset"] == "PP":
            ax_in = ax1.inset_axes([0.38, 0.22, 0.56, 0.34])
            ax_in.set_zorder(10)
            ax_in.patch.set_facecolor("white")
            m = (y > 0) & (y <= 0.02)
            ax_in.semilogx(y[m], t1[m], color="tab:blue", lw=1.8)
            ax_in.semilogx(y[m], t2[m], color="tab:orange", lw=1.8)
            for q in quads:
                if q.y2_gas < 0.05:
                    ax_in.plot(q.y2_gas, q.T, "ko", ms=4.2, zorder=6)
            ax_in.set_ylim(279.5, 282.2)
            ax_in.tick_params(labelsize=7.5)
            ax_in.set_title("Trace $Q_1$ (sI$\\to$sII)", fontsize=8.0)
            ax_in.grid(True, alpha=0.25)
        elif spec["inset"] == "E2":
            ax_in = ax1.inset_axes([0.34, 0.10, 0.56, 0.40])
            ax_in.set_zorder(10)
            ax_in.patch.set_facecolor("white")
            ax_in.plot(np.where(t1c >= t2c, y, np.nan), np.where(t1c >= t2c, t1, np.nan), color="tab:blue", lw=1.9)
            ax_in.plot(np.where(t2c >= t1c, y, np.nan), np.where(t2c >= t1c, t2, np.nan), color="tab:orange", lw=1.9)
            ax_in.axhline(T_sl, color="crimson", ls="--", lw=1.1)
            for q in quads:
                ax_in.plot(q.y2_gas, q.T, "ko", ms=4.2, zorder=6)
            ax_in.set_xlim(0.10, 0.42)
            ax_in.set_ylim(276.95, 277.80)
            ax_in.tick_params(labelsize=7.5)
            ax_in.set_title("Zoom: sI peak & $Q_1$ valley", fontsize=8.0)
            ax_in.grid(True, alpha=0.25)
        elif spec["inset"] == "EP":
            ax_in = ax1.inset_axes([0.14, 0.28, 0.58, 0.40])
            ax_in.set_zorder(10)
            ax_in.patch.set_facecolor("white")
            ax_in.plot(np.where(t1c >= t2c, y, np.nan), np.where(t1c >= t2c, t1, np.nan), color="tab:blue", lw=1.9)
            ax_in.plot(np.where(t2c >= t1c, y, np.nan), np.where(t2c >= t1c, t2, np.nan), color="tab:orange", lw=1.9)
            ax_in.axhline(T_sl, color="crimson", ls="--", lw=1.1)
            for q in quads:
                if q.y2_gas < 0.1:
                    ax_in.plot(q.y2_gas, q.T, "ko", ms=4.2, zorder=6)
            ax_in.set_xlim(-0.005, 0.45)
            ax_in.set_ylim(279.55, 280.75)
            ax_in.tick_params(labelsize=7.5)
            ax_in.set_title("Zoom: $Q_1$ & floating sII", fontsize=8.0)
            ax_in.grid(True, alpha=0.25)

        # --- Bottom sub-row of block: Critical isothermal slice (f1, f2) ---
        ax2 = fig.add_subplot(gs[block_row * 3 + 1, col])
        axes_f.append(ax2)
        sl = extract_binary_isothermal_domains(
            T_sl, P_Pa, (gA, gB), DEFAULT_STRUCTURES, use_eos=True, n_theta=260, n_s=10, water_phase="auto"
        )
        fc = sl.fluid_curve
        ax2.plot(fc.f1 / 1e6, fc.f2 / 1e6, "k-", lw=2.0, label=r"$\mathcal{C}_F$")
        s_cap = 1.6 * float(np.max(sl.s_F))
        sw_p = np.where(sl.s_W <= s_cap, sl.s_W, np.nan)
        ax2.plot(sw_p * np.cos(sl.thetas) / 1e6, sw_p * np.sin(sl.thetas) / 1e6, "g--", lw=1.6, label=r"$s_W(\theta)$")
        for sname, c_hex in ((sA, "tab:blue"), (sB, "tab:orange")):
            for idx_lp, lf in enumerate(sl.loops_f[sname]):
                ax2.fill(lf[:, 0] / 1e6, lf[:, 1] / 1e6, color=c_hex, alpha=0.42)
                ax2.plot(lf[:, 0] / 1e6, lf[:, 1] / 1e6, color=c_hex, lw=1.4)
        for band in sl.coexistence_bands:
            ax2.plot(band.f_points[:, 0] / 1e6, band.f_points[:, 1] / 1e6, "k--", lw=1.7, zorder=7)
        if fc.vle_pinch is not None:
            vp = fc.vle_pinch
            ax2.plot(vp.f1_Pa / 1e6, vp.f2_Pa / 1e6, "rD", ms=5.5, zorder=8)

        ax2.set_xlim(0.0, 1.12 * float(np.max(fc.f1)) / 1e6)
        ax2.set_ylim(0.0, 1.12 * float(np.max(fc.f2)) / 1e6)
        ax2.set_xlabel(f"$f_1$ ({gA.name}) [MPa]")
        ax2.set_ylabel(f"$f_2$ ({gB.name}) [MPa]")
        n_bands = len(sl.coexistence_bands)
        ax2.set_title(
            f"$T = {T_sl:.2f}$ K: {len(sl.loops_f[sA])} sI + {len(sl.loops_f[sB])} sII"
            + (f" ({n_bands} coex.)" if n_bands else " (pinched)"),
            fontsize=9.8,
        )
        ax2.text(
            0.97,
            0.96,
            spec["fingerprint"],
            transform=ax2.transAxes,
            ha="right",
            va="top",
            fontsize=8.3,
            bbox=dict(
                boxstyle="round,pad=0.28",
                facecolor="#eef6fc" if spec["group"] == "peritectic" else "#fff5eb",
                alpha=0.92,
                edgecolor="#5d8aa8" if spec["group"] == "peritectic" else "#c97a40",
            ),
        )
        ax2.grid(True, alpha=0.28)

    fig.subplots_adjust(left=0.060, right=0.985, top=0.885, bottom=0.045)

    # Draw stepped dashed separator between Peritectic (top-left 2: P, PP) and Eutectic (E0 + bottom row E1, E2, EP)
    p00 = axes_t[0].get_position()
    p01 = axes_t[1].get_position()
    p02 = axes_t[2].get_position()
    p11 = axes_f[1].get_position()
    p20 = axes_t[3].get_position()

    x_sep = 0.5 * (p01.x1 + p02.x0)
    y_sep = 0.5 * ((p11.y0 - 0.036) + (p20.y1 + 0.048))
    y_top = 0.975
    fig.add_artist(
        Line2D([p00.x0 - 0.035, x_sep, x_sep], [y_sep, y_sep, y_top], transform=fig.transFigure, color="dimgray", ls="--", lw=1.8, alpha=0.8)
    )
    fig.text(
        0.5 * (p00.x0 + p01.x1),
        0.955,
        "PERITECTIC-LIKE (Paper I): Continuous sI/sII Contact",
        ha="center",
        va="center",
        fontsize=11.2,
        fontweight="bold",
        color="#1b4f72",
    )
    fig.text(
        0.5 * (p02.x0 + p02.x1),
        0.955,
        "EUTECTIC-LIKE (this work):\nLw+F Gap & Floating Islands",
        ha="center",
        va="center",
        fontsize=10.8,
        fontweight="bold",
        color="#7e2f00",
    )

    out = Path(__file__).resolve().parent / "figures" / "overview_6classes_complete.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
