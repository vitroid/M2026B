#!/usr/bin/env python3
"""Generate 2D cross-section and 3D (z2, r, T) phase-diagram panels for Categories 4-7.

Builds directly on the M2026 grand-potential formulation in ``vdwp`` (automatic Ih/Lw
switching at T_ice(P), PR-EOS + convex-hull VLE fluid boundary, exact pinch-off island
extraction, and chord-normal sI+sII coexistence bands).

Usage example:
    poetry run python plot_atlas.py --pair C3H8 C2H6 --P 50 --cat 4 --out figures/cat4_c3h8_c2h6.png
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

import vdwp
from vdwp.equilibrium import (
    QuadruplePoint,
    RidgePoint,
    compute_binary_three_phase_ridge,
    extract_binary_isothermal_domains,
)
from vdwp.models import GuestParams, StructureParams
from vdwp.physconst import ATM_TO_PA
from vdwp.reference import ice_melting_temperature

from guests import DEFAULT_STRUCTURES, GUEST_BY_NAME


def _save_fig(fig: object, paths: Sequence[str]) -> None:
    for out in paths:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        dpi = 200 if out.endswith(".png") else None
        fig.savefig(out, dpi=dpi, bbox_inches="tight")  # type: ignore[attr-defined]
        print(f"Saved plot to {out}")


def _auto_slice_temperatures(
    ridges: dict[str, list[RidgePoint]],
    quads: list[QuadruplePoint],
    T_ice: float,
) -> tuple[float, float, float]:
    """Choose (T_below, T_above, T_min_3d) highlighting eutectic pinch-off and floating islands."""
    t_sI = np.array([p.T_diss for p in ridges["sI"]], dtype=np.float64)
    t_sII = np.array([p.T_diss for p in ridges["sII"]], dtype=np.float64)
    t_sI_cmp = np.where(np.isfinite(t_sI), t_sI, -np.inf)
    t_sII_cmp = np.where(np.isfinite(t_sII), t_sII, -np.inf)
    t_best = np.fmax(t_sI, t_sII)
    t_A = float(t_best[0])
    t_B = float(t_best[-1])
    t_max = float(np.nanmax(t_best))

    # Stable peak temperature of each crystal structure
    sI_peak = float(np.max(np.where(t_sI_cmp >= t_sII_cmp, t_sI_cmp, -np.inf)))
    sII_peak = float(np.max(np.where(t_sII_cmp >= t_sI_cmp, t_sII_cmp, -np.inf)))
    lower_peak = min(sI_peak, sII_peak)

    if quads:
        q_eut = min(quads, key=lambda q: q.T)
        T_eut = q_eut.T
        T_below = T_eut - max(1.5, 0.25 * max(t_max - T_eut, 2.0))
        if np.isfinite(lower_peak) and lower_peak > T_eut + 0.04:
            # Slice inside the two-island / eutectic-corridor window (between T_eut and lower_peak)
            floor_T = max(T_eut, t_A) if lower_peak > t_A + 0.03 else T_eut
            T_above = 0.5 * (floor_T + lower_peak)
        elif t_max > T_eut + 0.4:
            if t_A > T_eut + 0.15 and t_max > t_A + 0.15:
                T_above = t_A + 0.35 * (t_max - t_A)
            else:
                T_above = T_eut + 0.45 * min(t_max - T_eut, max(t_A - T_eut, 1.5))
        else:
            T_above = T_eut + 0.25
        T_min_3d = min(T_below - 4.0, T_ice - 5.0 if T_eut - T_ice < 18.0 else T_below - 6.0)
    else:
        T_below = t_max - 4.0
        T_above = t_max - 1.0
        T_min_3d = T_below - 6.0

    return float(T_below), float(T_above), float(T_min_3d)


def plot_binary_atlas_panel(
    guest_a: GuestParams,
    guest_b: GuestParams,
    P_atm: float,
    *,
    category_label: str = "",
    structures: Sequence[StructureParams] = DEFAULT_STRUCTURES,
    use_eos: bool = True,
    T_below: float | None = None,
    T_above: float | None = None,
    T_min_3d: float | None = None,
    n_y: int = 90,
    n_T_3d: int = 34,
    output_paths: Sequence[str] = (),
) -> None:
    """Render a 2x2 diagnostic/publication atlas panel for a single binary system."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 10})

    P_Pa = P_atm * ATM_TO_PA
    T_ice = ice_melting_temperature(P_Pa, structures[0])
    sA, sB = structures[0].name, structures[1].name

    ridges, quads = compute_binary_three_phase_ridge(
        P_Pa,
        (guest_a, guest_b),
        structures,
        use_eos=use_eos,
        n_y=n_y,
        T_min=150.0,
        T_max=335.0,
        n_grid=400,
        water_phase="auto",
    )

    auto_below, auto_above, auto_min3d = _auto_slice_temperatures(ridges, quads, T_ice)
    T_lo = auto_below if T_below is None else T_below
    T_hi = auto_above if T_above is None else T_above
    T_3d_min = auto_min3d if T_min_3d is None else T_min_3d

    y_sI = np.array([p.y2_gas for p in ridges[sA]], dtype=np.float64)
    t_sI = np.array([p.T_diss for p in ridges[sA]], dtype=np.float64)
    y_sII = np.array([p.y2_gas for p in ridges[sB]], dtype=np.float64)
    t_sII = np.array([p.T_diss for p in ridges[sB]], dtype=np.float64)
    t_best = np.fmax(t_sI, t_sII)
    t_A = float(t_best[0])
    t_max = float(np.nanmax(t_best))

    fig = plt.figure(figsize=(14.2, 11.0))
    eos_tag = "PR-EOS + VLE" if use_eos else "Ideal gas"
    title_prefix = f"{category_label}: " if category_label else ""
    fig.suptitle(
        f"{title_prefix}{guest_a.name} + {guest_b.name} at $P = {P_atm:g}$ atm ({eos_tag}, 3-shell Kihara)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )

    # ------------------------------------------------------------------
    # (a) 3-phase dissociation ridge T_diss(y2) with Naito +/- shading
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(2, 2, 1)
    t_sI_cmp = np.where(np.isfinite(t_sI), t_sI, -np.inf)
    t_sII_cmp = np.where(np.isfinite(t_sII), t_sII, -np.inf)
    sI_win = t_sI_cmp >= t_sII_cmp
    sII_win = t_sII_cmp >= t_sI_cmp

    ax_a.plot(y_sI, t_sI, color="tab:blue", ls="--", lw=1.0, alpha=0.45)
    ax_a.plot(y_sII, t_sII, color="tab:orange", ls="--", lw=1.0, alpha=0.45)
    ax_a.plot(
        np.where(sI_win, y_sI, np.nan),
        np.where(sI_win, t_sI, np.nan),
        color="tab:blue",
        lw=2.5,
        label="sI stable",
    )
    ax_a.plot(
        np.where(sII_win, y_sII, np.nan),
        np.where(sII_win, t_sII, np.nan),
        color="tab:orange",
        lw=2.5,
        label="sII stable",
    )

    for idx_q, q in enumerate(quads):
        ax_a.plot(q.y2_gas, q.T, "ko", ms=5.8, zorder=6)
        dx = 10 if q.y2_gas < 0.7 else -70
        ax_a.annotate(
            f"$Q_{idx_q+1}$: $y_2={q.y2_gas:.3f}$\n${q.T:.2f}$ K",
            xy=(q.y2_gas, q.T),
            xytext=(dx, -22),
            textcoords="offset points",
            fontsize=8.0,
            arrowprops=dict(arrowstyle="->", lw=0.8),
        )

    if T_3d_min < T_ice < t_max + 1.0:
        ax_a.axhline(T_ice, color="tab:cyan", ls="-.", lw=1.1, alpha=0.8, label=rf"$T_{{\mathrm{{ice}}}}={T_ice:.2f}$ K")
    for Ts, ls_t, lbl_t in [(T_lo, ":", f"$T_{{lo}}={T_lo:.2f}$ K"), (T_hi, "--", f"$T_{{hi}}={T_hi:.2f}$ K")]:
        ax_a.axhline(Ts, color="dimgray", ls=ls_t, lw=1.0, alpha=0.8)
        right_crowded = any(q.y2_gas > 0.7 and abs(q.T - Ts) < 12.0 for q in quads)
        if right_crowded:
            ax_a.text(0.015, Ts + 0.35, lbl_t, ha="left", va="bottom", fontsize=7.8, color="dimgray")
        else:
            ax_a.text(0.985, Ts + 0.15, lbl_t, ha="right", va="bottom", fontsize=7.8, color="dimgray")

    y_lo_lim = min(float(np.nanmin(t_best)), T_lo) - 2.0
    ax_a.set_xlim(-0.02, 1.02)
    ax_a.set_ylim(y_lo_lim, t_max + max(1.5, 0.12 * (t_max - y_lo_lim)))
    ax_a.set_xlabel(f"Fluid {guest_b.name} mole fraction $y_2$")
    ax_a.set_ylabel("Temperature $T$ [K]")
    ax_a.set_title("(a) 3-phase dissociation ridge $T_{\\mathrm{diss}}(y_2)$")
    ax_a.legend(loc="best", fontsize=7.6, framealpha=0.9)
    ax_a.grid(True, alpha=0.28)

    # ------------------------------------------------------------------
    # (b) Fugacity-space slice at T_hi (pinch-off / floating island)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(2, 2, 2)
    sl_hi = extract_binary_isothermal_domains(
        T_hi, P_Pa, (guest_a, guest_b), structures, use_eos=use_eos, n_theta=260, n_s=12, water_phase="auto"
    )
    fc_hi = sl_hi.fluid_curve
    ax_b.plot(fc_hi.f1 / 1e6, fc_hi.f2 / 1e6, "k-", lw=2.0, label=r"Fluid $\mathcal{C}_F$ ($H+F$)")
    th = sl_hi.thetas
    # Plot full s_W curve clipped to reasonable axis range so gap is visible!
    s_cap = 1.6 * float(np.max(sl_hi.s_F))
    s_w_plot = np.where(sl_hi.s_W <= s_cap, sl_hi.s_W, np.nan)
    ax_b.plot(
        s_w_plot * np.cos(th) / 1e6,
        s_w_plot * np.sin(th) / 1e6,
        color="tab:green",
        lw=1.8,
        ls="--",
        label=r"Water boundary $s_W(\theta)$",
    )
    for sname, col in ((sA, "tab:blue"), (sB, "tab:orange")):
        for idx_lp, lf in enumerate(sl_hi.loops_f[sname]):
            ax_b.fill(lf[:, 0] / 1e6, lf[:, 1] / 1e6, color=col, alpha=0.38, label=f"{sname} stable" if idx_lp == 0 else None)
            ax_b.plot(lf[:, 0] / 1e6, lf[:, 1] / 1e6, color=col, lw=1.4)
    for band in sl_hi.coexistence_bands:
        ax_b.plot(band.f_points[:, 0] / 1e6, band.f_points[:, 1] / 1e6, "k--", lw=1.5)
    if fc_hi.vle_pinch is not None:
        vp = fc_hi.vle_pinch
        ax_b.plot(vp.f1_Pa / 1e6, vp.f2_Pa / 1e6, "rD", ms=6.0, zorder=7, label="VLE pinch")

    ax_b.set_xlim(0.0, 1.15 * float(np.max(fc_hi.f1)) / 1e6)
    ax_b.set_ylim(0.0, 1.15 * float(np.max(fc_hi.f2)) / 1e6)
    ax_b.set_xlabel(f"$f_1$ ({guest_a.name}) [MPa]")
    ax_b.set_ylabel(f"$f_2$ ({guest_b.name}) [MPa]")
    ax_b.set_title(
        f"(b) Fugacity slice at $T_{{hi}}={T_hi:.2f}$ K "
        f"({len(sl_hi.loops_f[sA])} sI + {len(sl_hi.loops_f[sB])} sII islands)"
    )
    ax_b.legend(loc="upper right", fontsize=7.6, framealpha=0.9)
    ax_b.grid(True, alpha=0.28)

    # ------------------------------------------------------------------
    # (c) Composition slice (r1, r2) comparing T_lo (bridged) & T_hi (pinched)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(2, 2, 3)
    sl_lo = extract_binary_isothermal_domains(
        T_lo, P_Pa, (guest_a, guest_b), structures, use_eos=use_eos, n_theta=260, n_s=12, water_phase="auto"
    )
    r_line = np.linspace(0.0, 8.0 / 46.0, 40)
    ax_c.plot(r_line, 8.0 / 46.0 - r_line, color="tab:blue", ls=":", lw=0.8, alpha=0.45)
    r_line2 = np.linspace(0.0, 24.0 / 136.0, 40)
    ax_c.plot(r_line2, 24.0 / 136.0 - r_line2, color="tab:orange", ls=":", lw=0.8, alpha=0.45)

    # Plot T_lo (light background + coexistence bands/tie-lines)
    for idx_b, band in enumerate(sl_lo.coexistence_bands):
        poly = band.polygon_r
        ax_c.fill(
            poly[:, 0], poly[:, 1], color="lightgray", alpha=0.55,
            label=rf"sI+sII at $T_{{lo}}={T_lo:.2f}$ K" if idx_b == 0 else None,
        )
        step = max(1, len(band.r_first) // 10)
        for p1, p2 in zip(band.r_first[::step], band.r_second[::step]):
            ax_c.plot([p1[0], p2[0]], [p1[1], p2[1]], color="dimgray", lw=0.75, alpha=0.65)
    for sname, col in ((sA, "tab:blue"), (sB, "tab:orange")):
        for idx_lp, loop in enumerate(sl_lo.loops_r[sname]):
            ax_c.fill(loop[:, 0], loop[:, 1], color=col, alpha=0.22, label=f"{sname} ($T_{{lo}}$)" if idx_lp == 0 else None)
            ax_c.plot(loop[:, 0], loop[:, 1], color=col, lw=1.0, ls="--", alpha=0.75)

    # Overlay T_hi (bold solid islands after pinch-off!)
    for sname, col in ((sA, "#084594"), (sB, "#cc4c02")):
        for idx_lp, loop in enumerate(sl_hi.loops_r[sname]):
            ax_c.fill(loop[:, 0], loop[:, 1], color=col, alpha=0.55, label=f"{sname} ($T_{{hi}}$)" if idx_lp == 0 else None)
            ax_c.plot(loop[:, 0], loop[:, 1], color=col, lw=2.0)

    ax_c.set_xlim(-0.005, 0.185)
    ax_c.set_ylim(-0.005, 0.185)
    ax_c.set_xlabel(f"{guest_a.name}/water molar ratio $r_1$")
    ax_c.set_ylabel(f"{guest_b.name}/water molar ratio $r_2$")
    ax_c.set_title(f"(c) Hydrate composition slice: $T_{{lo}}={T_lo:.2f}$ K vs. $T_{{hi}}={T_hi:.2f}$ K")
    ax_c.legend(loc="upper right", fontsize=7.5, framealpha=0.9)
    ax_c.grid(True, alpha=0.28)

    # ------------------------------------------------------------------
    # (d) 3D stability & sI+sII coexistence volumes in (z2, r, T)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(2, 2, 4, projection="3d")
    T_grid_parts = [np.linspace(T_3d_min, t_max - 0.03, n_T_3d)]
    if T_3d_min < T_ice < t_max:
        T_grid_parts.append(np.array([T_ice]))
    for q in quads:
        if T_3d_min < q.T < t_max:
            T_grid_parts.append(np.array([q.T - 0.05, q.T + 0.05]))
    T_levels = np.unique(np.concatenate(T_grid_parts))

    colors = {sA: "#1f77b4", sB: "#ff7f0e"}
    for Tv in T_levels:
        sl3 = extract_binary_isothermal_domains(
            float(Tv), P_Pa, (guest_a, guest_b), structures, use_eos=use_eos, n_theta=160, n_s=8, water_phase="auto"
        )
        is_ice = abs(sl3.T - T_ice) < 1e-4
        for sname in (sA, sB):
            col = colors[sname]
            for loop in sl3.loops_r[sname]:
                r1, r2 = loop[:, 0], loop[:, 1]
                rt = r1 + r2
                z2 = np.where(rt > 0.0, r2 / rt, 0.0)
                t_arr = np.full_like(r1, sl3.T)
                ax_d.add_collection3d(
                    Poly3DCollection(
                        [list(zip(z2, rt, t_arr))],
                        facecolor=col,
                        edgecolor="cyan" if is_ice else col,
                        alpha=0.28,
                        linewidths=1.2 if is_ice else 0.55,
                    )
                )
        for band in sl3.coexistence_bands:
            poly = band.polygon_z2r(n_cap=8)
            t_arr = np.full(len(poly), sl3.T)
            ax_d.add_collection3d(
                Poly3DCollection(
                    [list(zip(poly[:, 0], poly[:, 1], t_arr))],
                    facecolor="#808080",
                    edgecolor="#555555",
                    alpha=0.22,
                    linewidths=0.45,
                )
            )

    # Overlay 3-phase ridge in 3D hydrate composition space
    for sname, col in ((sA, "#08306b"), (sB, "#a63603")):
        r1_p = np.array([p.r1 for p in ridges[sname]], dtype=np.float64)
        r2_p = np.array([p.r2 for p in ridges[sname]], dtype=np.float64)
        t_p = np.array([p.T_diss for p in ridges[sname]], dtype=np.float64)
        rt_p = r1_p + r2_p
        z2_p = np.where(rt_p > 0.0, r2_p / rt_p, np.nan)
        win_mask = sI_win if sname == sA else sII_win
        ax_d.plot(
            np.where(win_mask, z2_p, np.nan),
            np.where(win_mask, rt_p, np.nan),
            np.where(win_mask, t_p, np.nan),
            color=col,
            lw=2.0,
            zorder=10,
        )

    # Draw horizontal 4-phase invariant tie-line(s) at quadruple points
    for q in quads:
        z_q, r_q = vdwp.tieline_curve_z2r(q.r_first, q.r_second, n_pts=14)
        ax_d.plot(z_q, r_q, np.full_like(z_q, q.T), color="black", lw=2.2, zorder=12)

    ax_d.set_xlim(0.0, 1.0)
    ax_d.set_ylim(0.04, 0.185)
    ax_d.set_zlim(T_3d_min, t_max + 1.0)
    ax_d.set_xlabel(f"Hydrate {guest_b.name} fraction $z_2$")
    ax_d.set_ylabel("Total guest/water $r$")
    ax_d.set_zlabel("$T$ [K]")
    ax_d.set_title("(d) 3D stability & sI+sII coexistence volumes")
    ax_d.view_init(elev=22, azim=-128)
    ax_d.legend(
        handles=[
            Patch(facecolor="#1f77b4", alpha=0.5, label="sI single phase"),
            Patch(facecolor="#ff7f0e", alpha=0.5, label="sII single phase"),
            Patch(facecolor="#808080", alpha=0.4, label="sI + sII coexistence"),
        ],
        loc="upper left",
        fontsize=7.5,
    )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    if output_paths:
        _save_fig(fig, output_paths)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 2D+3D phase diagram atlas for a binary guest pair.")
    parser.add_argument("--pair", nargs=2, required=True, metavar=("A", "B"), help="Guest pair names (e.g. C3H8 C2H6)")
    parser.add_argument("--P", type=float, default=50.0, help="Pressure [atm]")
    parser.add_argument("--cat", type=str, default="", help="Category label for title (e.g. 'Category 4')")
    parser.add_argument("--ideal", action="store_true", help="Use ideal gas instead of PR-EOS+VLE")
    parser.add_argument("--T-lo", type=float, default=None, help="Lower isothermal slice temperature [K]")
    parser.add_argument("--T-hi", type=float, default=None, help="Upper isothermal slice temperature [K]")
    parser.add_argument("--T-min-3d", type=float, default=None, help="Minimum temperature for 3D plot [K]")
    parser.add_argument("--n-y", type=int, default=60, help="Number of ridge y2 grid points")
    parser.add_argument("--n-T", type=int, default=30, help="Number of 3D isothermal slices")
    parser.add_argument("--out", nargs="+", required=True, help="Output figure path(s)")
    args = parser.parse_args()

    gA = GUEST_BY_NAME[args.pair[0]]
    gB = GUEST_BY_NAME[args.pair[1]]
    plot_binary_atlas_panel(
        gA,
        gB,
        args.P,
        category_label=args.cat,
        use_eos=not args.ideal,
        T_below=args.T_lo,
        T_above=args.T_hi,
        T_min_3d=args.T_min_3d,
        n_y=args.n_y,
        n_T_3d=args.n_T,
        output_paths=args.out,
    )


if __name__ == "__main__":
    main()
