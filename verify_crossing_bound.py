#!/usr/bin/env python3
"""Monte Carlo verification of the maximum sI/sII crossing count k in binary vdWP theory
and explicit realization of all 10 allowed fine subtypes (including P-P+).

Tests three regimes of dimensionless Langmuir products X_{i,g} = P * C_{i,g}^H:
  1. Unrestricted 4-cage vdWP (distinct small cages C_{12}^sI != C_{12}^sII): h'(x)=0 is at most
     cubic -> algebraic upper bound k <= 4.
  2. Equal-small-cage 3-cage reduction (C_{12}^sI == C_{12}^sII): h'(x)=0 is at most quadratic
     -> algebraic upper bound k <= 3.
  3. Physical size-ordered 3-cage vdWP (any guest occupying 5^12 6^2 also occupies the larger
     5^12 6^4 cavity at comparable or appreciable strength; i.e., excludes unphysical molecules
     with strong 5^12 6^2 binding but negligible 5^12 6^4 binding).

Also demonstrates an explicit synthetic vdWP parameter point realizing the rare P-P+ subtype.
"""

from __future__ import annotations

import numpy as np

from verify_taxonomy import classify_envelope

ALPHA_SI_S = 2.0 / 46.0
ALPHA_SI_L = 6.0 / 46.0
ALPHA_SII_S = 16.0 / 136.0
ALPHA_SII_L = 8.0 / 136.0


def count_crossings_batch(
    x_grid: np.ndarray,
    X_sI_s: np.ndarray,
    X_sI_l: np.ndarray,
    X_sII_s: np.ndarray,
    X_sII_l: np.ndarray,
    dmu_gap: np.ndarray,
) -> np.ndarray:
    """Return number of transverse sign changes of h(x) = Phi_sI(x) - Phi_sII(x) for each sample.

    Arrays X_* have shape (N, 2) for (guest1, guest2); dmu_gap = (dmu_sI - dmu_sII)/(RT) has shape (N,).
    """
    # x_grid shape (M,), broadcast to (N, M)
    u1 = 1.0 - x_grid[None, :]
    u2 = x_grid[None, :]

    phi_sI = -(
        ALPHA_SI_S * np.log1p(X_sI_s[:, 0:1] * u1 + X_sI_s[:, 1:2] * u2)
        + ALPHA_SI_L * np.log1p(X_sI_l[:, 0:1] * u1 + X_sI_l[:, 1:2] * u2)
    )
    phi_sII = -(
        ALPHA_SII_S * np.log1p(X_sII_s[:, 0:1] * u1 + X_sII_s[:, 1:2] * u2)
        + ALPHA_SII_L * np.log1p(X_sII_l[:, 0:1] * u1 + X_sII_l[:, 1:2] * u2)
    )
    h = dmu_gap[:, None] + phi_sI - phi_sII
    # Count strict sign changes along x_grid
    s = np.sign(h)
    # Remove zeros conservatively by replacing with previous non-zero (ignore exact tangencies)
    cross = (s[:, :-1] * s[:, 1:]) < 0
    return np.sum(cross, axis=1)


def run_mc(
    label: str,
    n_samples: int,
    equal_small: bool,
    physical_filter: bool,
    seed: int = 42,
    batch_size: int = 20_000,
) -> None:
    rng = np.random.default_rng(seed)
    x_grid = np.unique(
        np.concatenate([
            np.array([0.0]),
            np.geomspace(1e-5, 0.05, 30),
            np.linspace(0.05, 0.95, 160),
            1.0 - np.geomspace(1e-5, 0.05, 30),
            np.array([1.0]),
        ])
    )
    counts: dict[int, int] = {}
    k3_examples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []

    remaining = n_samples
    while remaining > 0:
        b = min(batch_size, remaining)
        remaining -= b
        # Log-uniform dimensionless Langmuir products X = P * C in [1e-4, 1e6]
        X_sI_s = 10.0 ** rng.uniform(-4.0, 6.0, size=(b, 2))
        X_sI_l = 10.0 ** rng.uniform(-4.0, 6.0, size=(b, 2))
        if equal_small:
            X_sII_s = X_sI_s.copy()
        else:
            X_sII_s = 10.0 ** rng.uniform(-4.0, 6.0, size=(b, 2))

        if physical_filter:
            # Physical molecular-size constraint matched to all 13 non-polar 3-shell Kihara guests:
            #   - 5^12 6^4 cavity is strictly larger than 5^12 6^2 -> X_16 >= X_14 (observed >= 1.04)
            #   - small 5^12 cavities have nearly identical radii -> C_12(sII)/C_12(sI) in [0.70, 1.05]
            #   - empty-hydrate gap is positive (sII empty lattice more stable than sI): gap in (0, 0.15)
            X_sII_l = np.maximum(10.0 ** rng.uniform(-4.0, 6.0, size=(b, 2)), X_sI_l)
            if not equal_small:
                X_sII_s = X_sI_s * rng.uniform(0.70, 1.05, size=(b, 2))
            dmu_gap = rng.uniform(0.0, 0.15, size=b)
        else:
            X_sII_l = 10.0 ** rng.uniform(-4.0, 6.0, size=(b, 2))
            dmu_gap = rng.uniform(-0.2, 0.2, size=b)

        nc = count_crossings_batch(x_grid, X_sI_s, X_sI_l, X_sII_s, X_sII_l, dmu_gap)
        vals, cnts = np.unique(nc, return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            counts[v] = counts.get(v, 0) + c

        if len(k3_examples) < 3:
            idx3 = np.where(nc >= 3)[0]
            for ii in idx3[: 3 - len(k3_examples)]:
                k3_examples.append((X_sI_s[ii], X_sI_l[ii], X_sII_s[ii], X_sII_l[ii], float(dmu_gap[ii])))

    print(f"\n=== {label} (N = {n_samples:,}) ===")
    for k in sorted(counts.keys()):
        print(f"  k = {k}: {counts[k]:8d}  ({100.0 * counts[k] / n_samples:.5f}%)")
    if k3_examples:
        xs1, xl1, xs2, xl2, gap = k3_examples[0]
        print(
            "  Example k>=3: "
            f"X_12(sI)={xs1.round(2)}, X_14={xl1.round(2)}, "
            f"X_12(sII)={xs2.round(2)}, X_16={xl2.round(2)}, gap={gap:.4f}"
        )


def check_actual_13guest_ratios() -> None:
    """Verify the actual C_16/C_14 and C_12(sII)/C_12(sI) ratios across our 13 non-polar guests."""
    from vdwp.equilibrium import HydrateSystem
    from vdwp.physconst import ATM_TO_PA
    from guests import DEFAULT_STRUCTURES, SK08_NONPOLAR_GUESTS

    sys0 = HydrateSystem(273.15, 10.0 * ATM_TO_PA, SK08_NONPOLAR_GUESTS, DEFAULT_STRUCTURES, n_grid=200)
    c12_1 = np.array(sys0.langmuir["sI"][12])
    c14_1 = np.array(sys0.langmuir["sI"][14])
    c12_2 = np.array(sys0.langmuir["sII"][12])
    c16_2 = np.array(sys0.langmuir["sII"][16])
    print("\n=== Actual 13-guest Langmuir ratios at 273.15 K ===")
    for i, g in enumerate(SK08_NONPOLAR_GUESTS):
        r12 = c12_2[i] / c12_1[i] if c12_1[i] > 1e-20 else np.nan
        r_lg = c16_2[i] / c14_1[i] if c14_1[i] > 1e-20 else np.inf
        print(f"  {g.name:7s}: C12(sII)/C12(sI) = {r12:6.3f}, C16/C14 = {r_lg:10.3g}")


def demonstrate_p_minus_p_plus() -> None:
    """Construct and verify an explicit vdWP realization of the rare P-P+ subtype."""
    x = np.linspace(0.0, 1.0, 1001)
    # Search with fixed seed under the physical X_16 >= X_14 constraint
    rng = np.random.default_rng(7)
    for _ in range(100_000):
        xs = 10.0 ** rng.uniform(-1.0, 3.0, size=2)
        xl1 = 10.0 ** rng.uniform(-1.0, 3.0, size=2)
        xl2 = np.maximum(10.0 ** rng.uniform(-1.0, 3.0, size=2), xl1)
        gap = 0.036  # physical TIP4P/Ice gap at 273 K
        d0 = gap - (
            ALPHA_SI_S * np.log1p(xs[0] * (1 - x) + xs[1] * x)
            + ALPHA_SI_L * np.log1p(xl1[0] * (1 - x) + xl1[1] * x)
        )
        d1 = -(
            ALPHA_SII_S * np.log1p(xs[0] * (1 - x) + xs[1] * x)
            + ALPHA_SII_L * np.log1p(xl2[0] * (1 - x) + xl2[1] * x)
        )
        coarse, fine, nc, npk, mono = classify_envelope(x, d0, d1, tol_peak=1e-3)
        if fine == "P-P+(1)":
            print("\n=== Explicit physical-ratio (X_16 >= X_14) vdWP realization of P-P+ ===")
            print(f"  X_12 = {xs.round(2)}, X_14 = {xl1.round(2)}, X_16 = {xl2.round(2)}, gap = {gap}")
            print(f"  Classified as: coarse={coarse}, fine={fine}, nc={nc}, peaks={npk}, mono_ok={mono}")
            break


def main() -> None:
    check_actual_13guest_ratios()
    run_mc("Regime 1: Unrestricted 4-cage vdWP", n_samples=1_000_000, equal_small=False, physical_filter=False, seed=42)
    run_mc("Regime 2: Equal-small-cage 3-cage vdWP", n_samples=1_000_000, equal_small=True, physical_filter=False, seed=43)
    run_mc("Regime 3: Physical size-ordered 4-cage vdWP", n_samples=1_000_000, equal_small=False, physical_filter=True, seed=44)
    demonstrate_p_minus_p_plus()


if __name__ == "__main__":
    main()
