#!/usr/bin/env python3
"""Publication-grade 2x2 benchmark & 3D double-floating-island atlas for the
Maekawa (2006) Kr + C2H6 (E2) clathrate hydrate system.

Panels:
  (a) Isothermal P_diss(y_C2H6) at 273.5 K and 276.5 K: direct overlay of
      zero-binary-fitting 3-shell Kihara + PR-EOS predictions on Maekawa (2006)
      Table 5 experimental data (showing both azeotropes & the sII/sI eutectic cusp).
  (b) Isobaric 3-phase dissociation ridge T_diss(y_Kr) at P = 7 atm (~0.71 MPa):
      M-shaped E2 ridge with both sI and sII peaks above pure C2H6 and pure Kr.
  (c) Isothermal non-stoichiometric (z_Kr, r) slice at T = 277.38 K (2 simultaneous
      detached floating islands: sI and sII) compared with T = 276.50 K (merged
      sI + sII band below T_eut).
  (d) 3D non-stoichiometric (z_Kr, r, T) stability & sI+sII coexistence volume
      showing the twin sI & sII peaks emerging above the eutectic saddle.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from vdwp.eos import pr_eos_mixture
from vdwp.equilibrium import (
    HydrateSystem,
    compute_binary_three_phase_ridge,
    extract_binary_isothermal_domains,
)
from vdwp.physconst import ATM_TO_PA, R_KJ
from vdwp.reference import delta_mu_beta_water

from guests import DEFAULT_STRUCTURES, GUEST_BY_NAME

# Exact experimental data from T. Maekawa, Fluid Phase Equilib. 243 (2006) 115-120, Table 5
MAEKAWA_KR_C2H6_273_5K = np.array(
    [
        [0.048, 0.851], [0.053, 0.837], [0.079, 0.741], [0.124, 0.657],
        [0.133, 0.645], [0.177, 0.592], [0.291, 0.533], [0.292, 0.534],
        [0.347, 0.511], [0.502, 0.504], [0.612, 0.531], [0.613, 0.535],
        [0.645, 0.515], [0.704, 0.504], [0.717, 0.503], [0.779, 0.488],
        [0.825, 0.481], [0.850, 0.476], [0.878, 0.478], [0.939, 0.473],
        [0.946, 0.478], [1.000, 0.486],
    ]
)

MAEKAWA_KR_C2H6_276_5K = np.array(
    [
        [0.071, 1.035], [0.077, 1.017], [0.109, 0.927], [0.158, 0.838],
        [0.171, 0.817], [0.214, 0.783], [0.312, 0.720], [0.322, 0.731],
        [0.373, 0.708], [0.474, 0.720], [0.501, 0.718], [0.582, 0.750],
        [0.584, 0.746], [0.585, 0.746], [0.588, 0.751], [0.589, 0.752],
        [0.592, 0.755], [0.603, 0.735], [0.604, 0.731], [0.669, 0.704],
        [0.680, 0.711], [0.711, 0.698], [0.714, 0.691], [0.794, 0.679],
        [0.838, 0.674], [0.855, 0.668], [0.859, 0.673], [0.860, 0.673],
        [0.885, 0.670], [0.907, 0.674], [0.943, 0.675], [0.947, 0.680],
        [0.951, 0.682], [0.954, 0.675], [1.000, 0.699],
    ]
)


def compute_isothermal_P_curves(T: float, gKr, gC2, n_pts: int = 121):
    """Compute sI and sII isothermal P_diss(y_C2H6) [MPa] via PR-EOS + 3-shell Kihara."""
    ys = np.linspace(0.0, 1.0, n_pts)
    sys0 = HydrateSystem(T, 1.0e6, (gKr, gC2), DEFAULT_STRUCTURES, n_grid=250)
    out = {}
    for st in DEFAULT_STRUCTURES:
        ps = np.full(n_pts, np.nan)
        for idx, y_c2 in enumerate(ys):
            def res(P: float) -> float:
                f_arr, _, _ = pr_eos_mixture(T, P, [1.0 - y_c2, y_c2], [gKr, gC2])
                f1, f2 = float(f_arr[0]), float(f_arr[1])
                val = delta_mu_beta_water(T, P, st)
                for cage, cnt in st.cage_counts.items():
                    c1, c2 = sys0.langmuir[st.name][cage]
                    val -= (cnt / st.nw) * R_KJ * T * np.log1p(c1 * f1 + c2 * f2)
                return val

            for pmax in (3.0e6, 2.0e7):
                try:
                    ps[idx] = brentq(res, 1.0e4, pmax) / 1.0e6
                    break
                except ValueError:
                    pass
        out[st.name] = ps
    return ys, out


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    gC2 = GUEST_BY_NAME["C2H6"]
    gKr = GUEST_BY_NAME["Kr"]
    sI_name, sII_name = DEFAULT_STRUCTURES[0].name, DEFAULT_STRUCTURES[1].name

    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9.8})
    fig = plt.figure(figsize=(13.6, 10.6))
    ax_a = fig.add_subplot(2, 2, 1)
    ax_b = fig.add_subplot(2, 2, 2)
    ax_c = fig.add_subplot(2, 2, 3)
    ax_d = fig.add_subplot(2, 2, 4, projection="3d")

    # -----------------------------------------------------------------------
    # Panel (a): Direct benchmark vs Maekawa (2006) Table 5 & Fig. 6
    # -----------------------------------------------------------------------
    for T, exp_data, marker, y_label_pos in [
        (276.5, MAEKAWA_KR_C2H6_276_5K, "s", 0.78),
        (273.5, MAEKAWA_KR_C2H6_273_5K, "o", 0.54),
    ]:
        ys, p_dict = compute_isothermal_P_curves(T, gKr, gC2, n_pts=141)
        p1, p2 = p_dict[sI_name], p_dict[sII_name]
        p1c = np.where(np.isfinite(p1), p1, np.inf)
        p2c = np.where(np.isfinite(p2), p2, np.inf)
        # Metastable extensions (faint dashed)
        ax_a.plot(ys, p1, color="tab:blue", ls="--", lw=0.9, alpha=0.45)
        ax_a.plot(ys, p2, color="tab:orange", ls="--", lw=0.9, alpha=0.45)
        # Stable branches
        ax_a.plot(
            np.where(p1c <= p2c, ys, np.nan),
            np.where(p1c <= p2c, p1, np.nan),
            color="tab:blue",
            lw=2.2,
        )
        ax_a.plot(
            np.where(p2c <= p1c, ys, np.nan),
            np.where(p2c <= p1c, p2, np.nan),
            color="tab:orange",
            lw=2.2,
        )
        # Experimental points from Maekawa (2006)
        ax_a.scatter(
            exp_data[:, 0],
            exp_data[:, 1],
            marker=marker,
            s=28,
            facecolors="white" if T == 273.5 else "#222222",
            edgecolors="#111111",
            linewidths=0.9,
            zorder=5,
            label=f"Maekawa (2006) exp. ({T:.1f} K)",
        )

    ax_a.set_yscale("log")
    ax_a.set_xlim(0.0, 1.02)
    ax_a.set_ylim(0.32, 1.65)
    ax_a.set_yticks([0.4, 0.5, 0.6, 0.8, 1.0, 1.5])
    ax_a.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_a.set_xlabel(r"Vapor mole fraction of $\mathrm{C_2H_6}$, $y_{\mathrm{C_2H_6}}$")
    ax_a.set_ylabel("Equilibrium dissociation pressure $P$ [MPa]")
    ax_a.set_title(r"(a) Isothermal $P$–$y$ benchmark vs. Maekawa (2006) Fig. 6 ($\mathrm{Kr+C_2H_6}$)")
    ax_a.annotate(
        "sII azeotrope\n(min #1)",
        xy=(0.37, 0.548),
        xytext=(0.18, 0.37),
        arrowprops=dict(arrowstyle="->", color="tab:orange", lw=1.1),
        fontsize=8.5,
        color="#a65200",
        fontweight="bold",
    )
    ax_a.annotate(
        "Eutectic cusp\n(sII $\\leftrightarrow$ sI)",
        xy=(0.67, 0.658),
        xytext=(0.48, 0.94),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.1),
        fontsize=8.5,
        color="#111111",
        fontweight="bold",
    )
    ax_a.annotate(
        "sI azeotrope\n(min #2)",
        xy=(0.80, 0.638),
        xytext=(0.74, 0.37),
        arrowprops=dict(arrowstyle="->", color="tab:blue", lw=1.1),
        fontsize=8.5,
        color="#0b4f8a",
        fontweight="bold",
    )
    handles_a = [
        Line2D([0], [0], color="tab:orange", lw=2.2, label="Model sII (3-shell Kihara + PR-EOS)"),
        Line2D([0], [0], color="tab:blue", lw=2.2, label="Model sI (zero binary fitting)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#222222", markeredgecolor="#111111", ms=5.5, label="Maekawa (2006) 276.5 K"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#111111", ms=5.5, label="Maekawa (2006) 273.5 K"),
    ]
    ax_a.legend(handles=handles_a, loc="upper right", fontsize=8.0, framealpha=0.92)
    ax_a.grid(True, which="both", alpha=0.25)

    # -----------------------------------------------------------------------
    # Panel (b): Isobaric M-shaped E2 ridge T_diss(y_Kr) at P = 7 atm
    # -----------------------------------------------------------------------
    P_atm = 7.0
    P_Pa = P_atm * ATM_TO_PA
    T_two_isl = 277.38
    T_merged = 276.50

    ridges, quads = compute_binary_three_phase_ridge(
        P_Pa, (gC2, gKr), DEFAULT_STRUCTURES, use_eos=True, n_y=55, T_min=230.0, T_max=295.0, n_grid=250
    )
    y_kr = np.array([p.y2_gas for p in ridges[sI_name]])
    t1 = np.array([p.T_diss for p in ridges[sI_name]])
    t2 = np.array([p.T_diss for p in ridges[sII_name]])
    t1c = np.where(np.isfinite(t1), t1, -np.inf)
    t2c = np.where(np.isfinite(t2), t2, -np.inf)

    ax_b.plot(y_kr, t1, color="tab:blue", ls="--", lw=1.0, alpha=0.45)
    ax_b.plot(y_kr, t2, color="tab:orange", ls="--", lw=1.0, alpha=0.45)
    ax_b.plot(np.where(t1c >= t2c, y_kr, np.nan), np.where(t1c >= t2c, t1, np.nan), color="tab:blue", lw=2.4, label="sI")
    ax_b.plot(np.where(t2c >= t1c, y_kr, np.nan), np.where(t2c >= t1c, t2, np.nan), color="tab:orange", lw=2.4, label="sII")
    for q in quads:
        ax_b.plot(q.y2_gas, q.T, "ko", ms=6.0, zorder=6, label=f"Eutectic $Q_1$ ({q.y2_gas:.3f}, {q.T:.2f} K)")
    ax_b.axhline(T_two_isl, color="crimson", ls="--", lw=1.4, label=f"2-island slice: $T={T_two_isl:.2f}$ K")
    ax_b.axhline(T_merged, color="#2e7d32", ls=":", lw=1.4, label=f"Merged slice: $T={T_merged:.2f}$ K")

    # Shade 2-floating-island window
    i_pk1 = int(np.nanargmax(np.where(t1c >= t2c, t1, -np.inf)))
    t_pk1 = float(t1[i_pk1])
    t_eut = float(quads[0].T)
    ax_b.axhspan(t_eut, t_pk1, color="crimson", alpha=0.10, zorder=0)

    ax_b.set_xlim(-0.02, 1.02)
    ax_b.set_ylim(272.5, 280.2)
    ax_b.set_xlabel(r"Gas mole fraction $y_{\mathrm{Kr}}$ ($= 1 - y_{\mathrm{C_2H_6}}$)")
    ax_b.set_ylabel("Three-phase dissociation temperature $T$ [K]")
    ax_b.set_title(r"(b) Isobaric M-shaped E2 ridge of $\mathrm{C_2H_6+Kr}$ at $P = 7$ atm ($\approx 0.71$ MPa)")
    ax_b.legend(loc="lower left", fontsize=8.0, framealpha=0.92)
    ax_b.grid(True, alpha=0.25)

    # Inset zooming on the sI peak + eutectic valley (placed cleanly in lower-middle open space)
    ax_in = ax_b.inset_axes([0.45, 0.09, 0.42, 0.34])
    ax_in.set_zorder(10)
    ax_in.patch.set_facecolor("white")
    ax_in.plot(y_kr, t1, color="tab:blue", ls="--", lw=0.9, alpha=0.45)
    ax_in.plot(y_kr, t2, color="tab:orange", ls="--", lw=0.9, alpha=0.45)
    ax_in.plot(np.where(t1c >= t2c, y_kr, np.nan), np.where(t1c >= t2c, t1, np.nan), color="tab:blue", lw=2.0)
    ax_in.plot(np.where(t2c >= t1c, y_kr, np.nan), np.where(t2c >= t1c, t2, np.nan), color="tab:orange", lw=2.0)
    ax_in.axhline(T_two_isl, color="crimson", ls="--", lw=1.2)
    ax_in.axhspan(t_eut, t_pk1, color="crimson", alpha=0.12, zorder=0)
    for q in quads:
        ax_in.plot(q.y2_gas, q.T, "ko", ms=4.5, zorder=6)
    ax_in.set_xlim(0.10, 0.40)
    ax_in.set_ylim(276.95, 277.80)
    ax_in.tick_params(labelsize=7.5)
    ax_in.set_title("Zoom: 2-island window (0.29 K)", fontsize=7.8, pad=2)
    ax_in.grid(True, alpha=0.25)

    # -----------------------------------------------------------------------
    # Panel (c): Isothermal (z_Kr, r) comparison: 277.38 K (2 floating islands)
    #            vs 276.50 K (merged sI + sII band below T_eut)
    # -----------------------------------------------------------------------
    def r12_to_z2r(arr: np.ndarray) -> np.ndarray:
        r_tot = arr[:, 0] + arr[:, 1]
        z2 = np.where(r_tot > 0.0, arr[:, 1] / r_tot, 0.0)
        return np.column_stack([z2, r_tot])

    dom_hi = extract_binary_isothermal_domains(
        T_two_isl, P_Pa, (gC2, gKr), DEFAULT_STRUCTURES, use_eos=True, n_theta=240, n_grid=250
    )
    dom_lo = extract_binary_isothermal_domains(
        T_merged, P_Pa, (gC2, gKr), DEFAULT_STRUCTURES, use_eos=True, n_theta=240, n_grid=250
    )

    # Draw merged T = 276.50 K outline softly in background
    for sname, col in [(sI_name, "tab:blue"), (sII_name, "tab:orange")]:
        for loop in dom_lo.loops_r[sname]:
            if len(loop) >= 3:
                zr = r12_to_z2r(loop)
                ax_c.fill(zr[:, 0], zr[:, 1], color=col, alpha=0.14, zorder=1)
                ax_c.plot(zr[:, 0], zr[:, 1], color=col, ls=":", lw=1.2, alpha=0.80, zorder=2)
    for band in dom_lo.coexistence_bands:
        poly = band.polygon_r
        if len(poly) >= 3:
            zr = r12_to_z2r(poly)
            ax_c.fill(zr[:, 0], zr[:, 1], color="#666666", alpha=0.20, zorder=2)
            ax_c.plot(zr[:, 0], zr[:, 1], color="#555555", ls=":", lw=1.0, alpha=0.80, zorder=2)

    # Draw detached 2 floating islands at T = 277.38 K boldly in foreground
    for sname, col in [(sI_name, "tab:blue"), (sII_name, "tab:orange")]:
        for loop in dom_hi.loops_r[sname]:
            if len(loop) >= 3:
                zr = r12_to_z2r(loop)
                ax_c.fill(zr[:, 0], zr[:, 1], color=col, alpha=0.85, zorder=4)
                ax_c.plot(zr[:, 0], zr[:, 1], color=col, lw=2.6, zorder=5)

    ax_c.set_xlim(-0.02, 0.88)
    ax_c.set_ylim(0.132, 0.178)
    ax_c.set_xlabel(r"Hydrate guest mole fraction $z_{\mathrm{Kr}} = r_{\mathrm{Kr}} / (r_{\mathrm{C_2H_6}} + r_{\mathrm{Kr}})$")
    ax_c.set_ylabel(r"Total guest-to-water ratio $r = r_{\mathrm{C_2H_6}} + r_{\mathrm{Kr}}$")
    ax_c.set_title(r"(c) Isothermal $(z_{\mathrm{Kr}}, r)$: two detached islands vs. merged band")
    ax_c.annotate(
        "Floating sI island\n($T = 277.38$ K)\n$z_{\\mathrm{Kr}} \\approx 0.20 \\; (\\sim 1/4)$",
        xy=(0.198, 0.161),
        xytext=(0.02, 0.1695),
        arrowprops=dict(arrowstyle="->", color="tab:blue", lw=1.2),
        fontsize=8.3,
        color="#0b4f8a",
        fontweight="bold",
    )
    ax_c.annotate(
        "Floating sII island\n($T = 277.38$ K)\n$z_{\\mathrm{Kr}} \\approx 0.64 \\; (\\sim 2/3)$",
        xy=(0.635, 0.1645),
        xytext=(0.56, 0.1695),
        arrowprops=dict(arrowstyle="->", color="tab:orange", lw=1.2),
        fontsize=8.3,
        color="#a65200",
        fontweight="bold",
    )
    ax_c.annotate(
        r"$L_w + F$ sea at $277.38$ K" + "\n" + r"$\downarrow$ sI + sII bridge at $276.50$ K",
        xy=(0.42, 0.156),
        xytext=(0.42, 0.140),
        arrowprops=dict(arrowstyle="->", color="crimson", lw=1.1),
        fontsize=8.1,
        color="crimson",
        ha="center",
    )
    handles_c = [
        Patch(facecolor="tab:blue", edgecolor="black", alpha=0.78, label=f"sI floating island ($T={T_two_isl:.2f}$ K)"),
        Patch(facecolor="tab:orange", edgecolor="black", alpha=0.78, label=f"sII floating island ($T={T_two_isl:.2f}$ K)"),
        Patch(facecolor="#888888", edgecolor="#555555", ls=":", alpha=0.25, label=f"Merged sI + (sI+sII) + sII ($T={T_merged:.2f}$ K)"),
    ]
    ax_c.legend(handles=handles_c, loc="lower left", fontsize=7.8, framealpha=0.92)
    ax_c.grid(True, alpha=0.25)

    # -----------------------------------------------------------------------
    # Panel (d): 3D (z_Kr, r, T) Twin-Peak Stability Volume at P = 7 atm
    # -----------------------------------------------------------------------
    T_slices = [274.5, 275.5, 276.2, 276.8, 277.15, 277.38, 277.48, 277.9, 278.4, 278.9]
    for T_sl in T_slices:
        dom = extract_binary_isothermal_domains(
            T_sl, P_Pa, (gC2, gKr), DEFAULT_STRUCTURES, use_eos=True, n_theta=180, n_grid=200
        )
        is_hi = abs(T_sl - T_two_isl) < 0.02
        for sname, col in [(sI_name, "tab:blue"), (sII_name, "tab:orange")]:
            for loop in dom.loops_r[sname]:
                if len(loop) >= 3:
                    zr = r12_to_z2r(loop)
                    verts = [[(float(pt[0]), float(pt[1]), T_sl) for pt in zr]]
                    poly = Poly3DCollection(
                        verts,
                        facecolors=col,
                        edgecolors="crimson" if is_hi else col,
                        linewidths=1.6 if is_hi else 0.55,
                        alpha=0.65 if is_hi else 0.28,
                    )
                    ax_d.add_collection3d(poly)
        for band in dom.coexistence_bands:
            bp = band.polygon_r
            if len(bp) >= 3:
                zr = r12_to_z2r(bp)
                verts = [[(float(pt[0]), float(pt[1]), T_sl) for pt in zr]]
                poly = Poly3DCollection(
                    verts, facecolors="#666666", edgecolors="#444444", linewidths=0.45, alpha=0.28
                )
                ax_d.add_collection3d(poly)

    ax_d.set_xlim(0.0, 0.80)
    ax_d.set_ylim(0.130, 0.172)
    ax_d.set_zlim(274.2, 279.4)
    ax_d.set_xlabel(r"$z_{\mathrm{Kr}}$", labelpad=6)
    ax_d.set_ylabel(r"$r$", labelpad=6)
    ax_d.set_zlabel(r"$T$ [K]", labelpad=5)
    ax_d.view_init(elev=22, azim=-58)
    ax_d.set_title(r"(d) 3D $(z_{\mathrm{Kr}}, r, T)$ twin-dome volume (red outline = $277.38$ K)")

    fig.suptitle(
        r"E2 Double-Dome Eutectic & Twin Floating Islands: Maekawa (2006) $\mathrm{Kr + C_2H_6}$ System",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

    out_path = Path(__file__).resolve().parent / "figures" / "fig_maekawa_kr_c2h6_e2.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
