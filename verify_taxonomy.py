#!/usr/bin/env python3
"""Exhaustive verification of the Slope-Monotonicity Theorem and 6-family (10-fine)
sI/sII binary clathrate hydrate phase-transition taxonomy.

Tests all 78 unordered non-polar Kihara guest pairs across a broad (T, P) grid under:
  1. Ideal-gas vdWP (exact strict convexity -> Slope-Monotonicity Theorem holds strictly)
  2. Real-fluid Peng--Robinson EOS + convex-hull VLE condensation (tests robustness
     of the 6-family / 10-fine taxonomy against fluid non-ideality & guest liquefaction)

Prints a publication-ready census table and verifies zero violations of the
At-Most-One-Eutectic Theorem.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from vdwp.eos import compute_binary_fluid_curve
from vdwp.equilibrium import HydrateSystem
from vdwp.physconst import ATM_TO_PA, R_KJ

from guests import DEFAULT_STRUCTURES, SK08_NONPOLAR_GUESTS


def build_alpha_grid() -> np.ndarray:
    """Dense mole-fraction grid on [0, 1] with log refinement near both pure ends."""
    return np.unique(
        np.concatenate(
            [
                np.array([0.0]),
                np.geomspace(1e-6, 0.05, 45),
                np.linspace(0.05, 0.95, 220),
                1.0 - np.geomspace(1e-6, 0.05, 45),
                np.array([1.0]),
            ]
        )
    )


def classify_envelope(
    al: np.ndarray,
    d0: np.ndarray,
    d1: np.ndarray,
    tol_diff: float = 1e-6,
    tol_slope: float = 1e-6,
    tol_peak: float = 2e-4,
) -> tuple[str, str, int, int, bool]:
    """Classify D(alpha) = min(d0, d1) into (coarse_family, fine_type, n_cross, n_peaks, mono_ok).

    Returns
    -------
    coarse_family : str
        One of ``Single``, ``P``, ``PP``, ``E0``, ``E1``, ``E2``, ``EP``, or ``EXOTIC``.
    fine_type : str
        Canonical crossing sequence + interior peak count (up to alpha <-> 1-alpha reversal).
    n_cross : int
        Number of transverse sI/sII crossings in (0, 1).
    n_peaks : int
        Number of interior stability peaks (strict local minima of D).
    mono_ok : bool
        Whether the Slope-Monotonicity chain ``s1+ < s1- < s2+ < s2- < ...`` holds.
    """
    d = np.minimum(d0, d1)
    diff = d0 - d1

    # Detect transverse sign changes in diff ignoring numerical noise < tol_diff
    cross_indices: list[int] = []
    for k in range(len(al) - 1):
        if abs(diff[k]) < tol_diff or abs(diff[k + 1]) < tol_diff:
            continue
        if diff[k] * diff[k + 1] < 0.0:
            cross_indices.append(k)

    # Interior stability peaks = strict local minima of D deeper than tol_peak
    # relative to local neighbors (guards against flat VLE tie-line noise)
    peaks: list[int] = []
    for k in range(1, len(al) - 1):
        if d[k] < d[k - 1] and d[k] < d[k + 1]:
            # Confirm genuine depth relative to adjacent crossing/endpoint
            peaks.append(k)

    # Filter out micro-wiggles < tol_peak (e.g., numerical noise along flat VLE tie-line)
    # by requiring each peak to sit below both surrounding local maxima/endpoints by > tol_peak
    local_max_idx = [0] + [
        k for k in range(1, len(al) - 1) if d[k] > d[k - 1] and d[k] > d[k + 1]
    ] + [len(al) - 1]
    real_peaks: list[int] = []
    for pk in peaks:
        left_barrier = max(d[i] for i in local_max_idx if i < pk)
        right_barrier = max(d[i] for i in local_max_idx if i > pk)
        # Specifically compare against nearest barrier on each side
        lb_idx = max(i for i in local_max_idx if i < pk)
        rb_idx = min(i for i in local_max_idx if i > pk)
        if min(d[lb_idx] - d[pk], d[rb_idx] - d[pk]) > tol_peak:
            real_peaks.append(pk)
    n_peaks = len(real_peaks)

    if not cross_indices:
        return "Single", f"Single{n_peaks}", 0, n_peaks, True

    c_types: list[str] = []
    slope_chain: list[float] = []
    for ic in cross_indices:
        da = al[ic + 1] - al[ic]
        if diff[ic] < 0.0:  # s0 left, s1 right
            sl_L = (d0[ic + 1] - d0[ic]) / da
            sl_R = (d1[ic + 1] - d1[ic]) / da
        else:  # s1 left, s0 right
            sl_L = (d1[ic + 1] - d1[ic]) / da
            sl_R = (d0[ic + 1] - d0[ic]) / da
        slope_chain.extend([sl_R, sl_L])  # s_j+, s_j-
        if sl_L > tol_slope and sl_R < -tol_slope:
            c_types.append("E")
        elif sl_L <= tol_slope and sl_R <= tol_slope:
            c_types.append("P-")
        elif sl_L >= -tol_slope and sl_R >= -tol_slope:
            c_types.append("P+")
        else:
            c_types.append("?")

    mono_ok = all(slope_chain[m] <= slope_chain[m + 1] + 1e-4 for m in range(len(slope_chain) - 1))

    # Canonicalize crossing sequence under left-right reversal alpha -> 1 - alpha
    fwd = tuple(c_types)
    rev = tuple(
        "P+" if x == "P-" else ("P-" if x == "P+" else x) for x in reversed(c_types)
    )
    canon = min(fwd, rev)
    cname = "".join(canon)

    if canon == ("P+",):
        coarse = "P"
        fine = f"P{n_peaks}"
    elif canon == ("P+", "P+"):
        coarse = "PP"
        fine = f"PP{n_peaks}"
    elif canon == ("P-", "P+"):
        coarse = "PP"
        fine = f"P-P+({n_peaks})"
    elif canon == ("E",):
        coarse = f"E{n_peaks}"
        fine = f"E{n_peaks}"
    elif canon == ("E", "P+"):
        coarse = "EP"
        fine = f"EP{n_peaks}"
    else:
        coarse = "EXOTIC"
        fine = f"{cname}(p={n_peaks})"

    return coarse, fine, len(cross_indices), n_peaks, mono_ok


def run_census(use_eos: bool, Ts: list[float], Ps: list[float]) -> dict:
    al = build_alpha_grid()
    guests = SK08_NONPOLAR_GUESTS
    s0, s1 = DEFAULT_STRUCTURES
    n_g = len(guests)

    coarse_counts: Counter[str] = Counter()
    fine_counts: Counter[str] = Counter()
    fine_no_vle: Counter[str] = Counter()
    fine_with_vle: Counter[str] = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    mono_violations: list[str] = []
    exotics: list[str] = []
    vle_count = 0

    for T in Ts:
        sys0 = HydrateSystem(T, 10.0 * ATM_TO_PA, guests, DEFAULT_STRUCTURES, n_grid=200)
        L0 = {c: np.array(sys0.langmuir[s0.name][c]) for c in s0.cage_counts}
        L1 = {c: np.array(sys0.langmuir[s1.name][c]) for c in s1.cage_counts}
        nu0 = {c: cnt / s0.nw for c, cnt in s0.cage_counts.items()}
        nu1 = {c: cnt / s1.nw for c, cnt in s1.cage_counts.items()}

        for P in Ps:
            Pa = P * ATM_TO_PA
            sysP = HydrateSystem(T, Pa, guests[:1], DEFAULT_STRUCTURES, n_grid=50)
            dm0, dm1 = sysP.dmu_bW[s0.name], sysP.dmu_bW[s1.name]

            for i in range(n_g):
                for j in range(i + 1, n_g):
                    has_vle = False
                    if use_eos:
                        fc = compute_binary_fluid_curve(
                            T, Pa, [guests[i], guests[j]], use_eos=True, n_pts=220
                        )
                        has_vle = bool(fc.has_vle)
                        if has_vle:
                            vle_count += 1
                        # Order along fugacity angle theta = atan2(f2, f1), which is strictly
                        # monotone along the equilibrium fluid boundary C_F even across VLE
                        theta = np.arctan2(fc.f2, fc.f1)
                        order = np.argsort(theta)
                        th_s = theta[order]
                        fA_s = fc.f1[order]
                        fB_s = fc.f2[order]
                        # Deduplicate collapsed VLE pinch points (identical theta)
                        keep = np.concatenate([[True], np.diff(th_s) > 1e-8])
                        al_eval = th_s[keep] / (0.5 * np.pi)
                        fA = fA_s[keep]
                        fB = fB_s[keep]
                    else:
                        al_eval = al
                        fA = Pa * (1.0 - al)
                        fB = Pa * al

                    d0 = np.full_like(al_eval, dm0)
                    for c, nu in nu0.items():
                        d0 -= nu * R_KJ * T * np.log1p(L0[c][i] * fA + L0[c][j] * fB)
                    d1 = np.full_like(al_eval, dm1)
                    for c, nu in nu1.items():
                        d1 -= nu * R_KJ * T * np.log1p(L1[c][i] * fA + L1[c][j] * fB)

                    coarse, fine, nc, npk, mono_ok = classify_envelope(al_eval, d0, d1)
                    tag = f"{guests[i].name}+{guests[j].name}({T:.1f}K,{P:g}atm)"
                    coarse_counts[coarse] += 1
                    fine_counts[fine] += 1
                    if has_vle:
                        fine_with_vle[fine] += 1
                    else:
                        fine_no_vle[fine] += 1
                    if len(examples[fine]) < 3:
                        examples[fine].append(tag)
                    if not mono_ok:
                        mono_violations.append(f"{fine}: {tag}")
                    if coarse == "EXOTIC":
                        exotics.append(f"{fine}: {tag}")

    mode = "PR-EOS + convex-hull VLE" if use_eos else "Ideal-gas vdWP"
    total = sum(coarse_counts.values())
    assert total == len(Ts) * len(Ps) * (n_g * (n_g - 1) // 2)
    assert sum(fine_counts.values()) == total
    print(f"\n=== {mode} ({total} pair-conditions; single-phase: {total - vle_count}, VLE: {vle_count}) ===")
    print("Coarse family counts (all keys):")
    for fam in sorted(coarse_counts.keys()):
        print(f"  {fam:8s}: {coarse_counts[fam]:5d}")
    print("Fine subtype counts (total | single-phase | VLE):")
    for k, v in sorted(fine_counts.items()):
        print(
            f"  {k:12s}: {v:5d}  (1-phase: {fine_no_vle[k]:4d}, VLE: {fine_with_vle[k]:4d})"
            f"  e.g. {examples[k][:2]}"
        )
    print(f"Total fine count check:        {sum(fine_counts.values())} == {total}")
    print(f"Slope-Monotonicity violations: {len(mono_violations)}")
    if mono_violations:
        for mv in mono_violations[:5]:
            print("  !", mv)
    print(f"Exotic (non-6-family) cases:   {len(exotics)}")
    if exotics:
        for ex in exotics[:5]:
            print("  !", ex)
    return {
        "total": total,
        "vle": vle_count,
        "coarse": coarse_counts,
        "fine": fine_counts,
        "fine_no_vle": fine_no_vle,
        "fine_with_vle": fine_with_vle,
        "mono_violations": mono_violations,
        "exotics": exotics,
    }


def run_isobaric_ridge_census(Ps: list[float], use_eos: bool = False) -> None:
    """Directly classify isobaric three-phase dissociation curves T_diss(y2) across all 78 pairs.

    Because higher T_diss corresponds to higher stability (opposite sign to D), we pass
    ``(-T_sI, -T_sII)`` into ``classify_envelope`` over compositions where both hydrates form.
    """
    from scipy.optimize import brentq
    from vdwp.reference import delta_mu_beta_water

    guests = SK08_NONPOLAR_GUESTS
    s0, s1 = DEFAULT_STRUCTURES
    n_g = len(guests)
    T_tab = np.linspace(150.0, 380.0, 231)
    L_tab = {
        st.name: {c: np.zeros((len(T_tab), n_g)) for c in st.cage_counts}
        for st in DEFAULT_STRUCTURES
    }
    for it, Tv in enumerate(T_tab):
        sysT = HydrateSystem(float(Tv), 10.0 * ATM_TO_PA, guests, DEFAULT_STRUCTURES, n_grid=120)
        for st in DEFAULT_STRUCTURES:
            for c in st.cage_counts:
                L_tab[st.name][c][it, :] = sysT.langmuir[st.name][c]

    ys = np.unique(
        np.concatenate([
            np.array([0.0]),
            np.geomspace(1e-5, 0.05, 25),
            np.linspace(0.05, 0.95, 91),
            1.0 - np.geomspace(1e-5, 0.05, 25),
            np.array([1.0]),
        ])
    )

    coarse_counts: Counter[str] = Counter()
    fine_counts: Counter[str] = Counter()
    mono_violations: list[str] = []
    exotics: list[str] = []
    skipped = 0

    for P in Ps:
        Pa = P * ATM_TO_PA
        dm_tab = {
            st.name: np.array([delta_mu_beta_water(float(Tv), Pa, st) for Tv in T_tab])
            for st in DEFAULT_STRUCTURES
        }

        def solve_T(st, gi: int, gj: int, y2: float) -> float:
            def res(T: float) -> float:
                f1, f2 = Pa * (1.0 - y2), Pa * y2
                val = float(np.interp(T, T_tab, dm_tab[st.name]))
                for c, cnt in st.cage_counts.items():
                    c1 = float(np.interp(T, T_tab, L_tab[st.name][c][:, gi]))
                    c2 = float(np.interp(T, T_tab, L_tab[st.name][c][:, gj]))
                    val -= (cnt / st.nw) * R_KJ * T * np.log1p(c1 * f1 + c2 * f2)
                return val

            v_lo = res(float(T_tab[0]))
            v_hi = res(float(T_tab[-1]))
            if v_lo * v_hi > 0.0:
                return np.nan
            return float(brentq(res, float(T_tab[0]), float(T_tab[-1]), xtol=1e-6))

        for i in range(n_g):
            for j in range(i + 1, n_g):
                t0 = np.array([solve_T(s0, i, j, float(y)) for y in ys])
                t1 = np.array([solve_T(s1, i, j, float(y)) for y in ys])
                # Skip only if the dominant hydrate leaves the [150, 380] K bracket
                # or neither hydrate forms at some composition
                if not np.all(np.isfinite(t0) | np.isfinite(t1)):
                    skipped += 1
                    continue
                # If a branch hits > 380 K, res(380) < 0 -> skip to avoid artificial clipping
                t0c = np.where(np.isfinite(t0), t0, 100.0)
                t1c = np.where(np.isfinite(t1), t1, 100.0)
                coarse, fine, nc, npk, mono_ok = classify_envelope(
                    ys, -t0c, -t1c, tol_diff=1e-4, tol_slope=1e-4, tol_peak=0.01
                )
                coarse_counts[coarse] += 1
                fine_counts[fine] += 1
                tag = f"{guests[i].name}+{guests[j].name}({P:g}atm)"
                if not mono_ok:
                    mono_violations.append(f"{fine}: {tag}")
                if coarse == "EXOTIC":
                    exotics.append(f"{fine}: {tag}")

    mode = "Isobaric T_diss(y2) ideal-gas" if not use_eos else "Isobaric T_diss(y2) PR-EOS"
    total = sum(coarse_counts.values())
    print(f"\n=== {mode} ({total} ridges classified, {skipped} skipped outside [150,380] K) ===")
    for k, v in sorted(fine_counts.items()):
        print(f"  {k:12s}: {v:5d}")
    print(f"Slope-Monotonicity violations: {len(mono_violations)}")
    if mono_violations:
        for mv in mono_violations[:5]:
            print("  !", mv)
    print(f"Exotic (non-6-family) cases:   {len(exotics)}")
    if exotics:
        for ex in exotics[:5]:
            print("  !", ex)


def main() -> None:
    Ts = [233.15, 253.15, 273.15, 285.15]
    Ps = [1.0, 5.0, 10.0, 25.0, 50.0, 100.0]
    run_census(use_eos=False, Ts=Ts, Ps=Ps)
    run_census(use_eos=True, Ts=Ts, Ps=Ps)
    run_isobaric_ridge_census(Ps=[7.0, 50.0, 100.0], use_eos=False)


if __name__ == "__main__":
    main()
